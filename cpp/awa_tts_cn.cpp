// Awa-TTS-CN: Chinese fork of Awa-TTS Ultra-Tiny Native Acoustic TTS Engine (Zero-STL C++20)
// Input: whitespace-separated pinyin tokens with tone digits (e.g. "jin1 tian1 ."), zh-l1-1 layout.
// Supports:
//   - Direct Hiragana / Katakana input (with optional ', /, _, punctuation) -> 24 kHz WAV
//   - Automatic 2-engine chaining with separate Kanji G2P engine (--g2p <g2p_bin> <g2p_model|cf|win|ext:...>)
//   - Supports K2FN (2 KB), K2V2 (2 KB), A5V2 (754 B), and A5HF (500 B Tied-Sign Hopfield FFN)!
// Build (macOS): clang++ -std=c++20 -Oz -fno-exceptions -fno-rtti -nostdlib++ -Wl,-dead_strip -Wl,-S awa_tts.cpp -o awa-tts && strip -x awa-tts
// Build (Linux): clang++ -std=c++20 -Oz -fno-exceptions -fno-rtti -Wl,--gc-sections -s awa_tts.cpp -o awa-tts -lm
// Build (Win)  : clang++ -std=c++20 -Oz -fno-exceptions -fno-rtti -s awa_tts.cpp -o awa-tts.exe
// Build-time Vocoder Quality Scaling (-DAWA_VOCODER_TIER=1|2|3, same 2KB / 754B models!):
//   -DAWA_VOCODER_TIER=3 (default): HQ 24 kHz Minimum-Phase Real-FFT STFT-OLA vocoder
//   -DAWA_VOCODER_TIER=2 (MCU)    : Zero-FFT 64-sample 16-bit Wavetable + Dual-SVF LFSR noise (~10x lighter vocoder!)
//   -DAWA_VOCODER_TIER=1 (APU)    : Zero-FFT Retro APU Direct (32-sample 4-bit Wave RAM + 15-bit LFSR noise!)
#ifndef AWA_VOCODER_TIER
#define AWA_VOCODER_TIER 3
#endif
#ifdef AWA_WASM
#include "awa_wasm_shim.h"
#else
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#define AWA_POPEN _popen
#define AWA_PCLOSE _pclose
#else
#define AWA_POPEN popen
#define AWA_PCLOSE pclose
#endif
#endif

static constexpr int VOCAB = 38;
static constexpr int N_BASE = 38;
static constexpr int N_ART = 24;
static constexpr int N_PROS = 16;
static constexpr int QMAX = 15;
static constexpr int N_SYM = 31;
static constexpr int CDF_TOT = 16384;
static constexpr float LOG_STEP_B = 0.038f;
static constexpr int SR = 24000;
static constexpr int HOP = 256;
static constexpr int N_FFT_H = 512;
static constexpr int N_BINS_H = 257;
static constexpr int N_FFT_N = 256;
static constexpr int N_BINS_N = 129;
static constexpr double PI = 3.14159265358979323846;

struct CnStyle { float pitch = 1.0f; float formant = 1.0f; float speed = 1.0f; float presence_db = 0.0f; float breath = 0.3f; float warm_db = 0.0f; float low_db = 0.0f; float air_db = 0.0f; };
static CnStyle g_style;

// Minimal growable pod array (zero libc++ / std::vector overhead!)
template <typename T>
struct Vec {
    T* d = nullptr;
    int n = 0, cap = 0;
    ~Vec() { std::free(d); }
    void reserve(int c) {
        if (c > cap) {
            int nc = cap ? cap * 2 : 64;
            while (nc < c) nc *= 2;
            d = (T*)std::realloc(d, (size_t)nc * sizeof(T));
            cap = nc;
        }
    }
    void resize(int m) { reserve(m); if (m > n) std::memset((void*)(d + n), 0, (size_t)(m - n) * sizeof(T)); n = m; }
    void push(T v) { if (n == cap) reserve(n + 1); d[n++] = v; }
    T& operator[](int i) { return d[i]; }
    const T& operator[](int i) const { return d[i]; }
};

// ---------------- IEEE 754 float16 -> float32 ----------------
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            out = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static uint16_t rd_u16(const uint8_t* b, int& at) {
    uint16_t v = (uint16_t)b[at] | ((uint16_t)b[at + 1] << 8);
    at += 2;
    return v;
}

static void unpack_i8(const uint8_t* b, int& at, float* out, int cnt) {
    float sc = f16_to_f32(rd_u16(b, at));
    for (int i = 0; i < cnt; i++) out[i] = (float)(int8_t)b[at + i] * sc;
    at += cnt;
}

// ---------------- Exact 30-Line Arithmetic / Range Decoder ----------------
static void build_cdf(uint8_t p0_b, uint8_t beta_b, int64_t cdf[N_SYM + 1]) {
    double p0 = 0.05 + (p0_b / 255.0) * 0.90;
    double beta = 0.15 + (beta_b / 255.0) * 2.50;
    double w[N_SYM], wsum = 0.0;
    for (int i = 0; i < N_SYM; i++) {
        int k = i - QMAX;
        w[i] = (k == 0) ? 0.0 : std::exp(-beta * std::abs(k));
        wsum += w[i];
    }
    int64_t counts[N_SYM], csum = 0;
    for (int i = 0; i < N_SYM; i++) {
        double p = (i == QMAX) ? p0 : (1.0 - p0) * (w[i] / wsum);
        int64_t c = (int64_t)std::llround(p * (CDF_TOT - N_SYM));
        if (c < 1) c = 1;
        counts[i] = c;
        csum += c;
    }
    counts[QMAX] += CDF_TOT - csum;
    if (counts[QMAX] < 1) {
        int best = 0;
        csum = 0;
        for (int i = 0; i < N_SYM; i++) {
            if (counts[i] < 1) counts[i] = 1;
            csum += counts[i];
            if (counts[i] > counts[best]) best = i;
        }
        counts[best] += CDF_TOT - csum;
    }
    cdf[0] = 0;
    for (int i = 0; i < N_SYM; i++) cdf[i + 1] = cdf[i] + counts[i];
}

static void range_decode(const uint8_t* buf, int blen, int n_syms, const int64_t cdf[N_SYM + 1], int16_t* out) {
    constexpr int64_t TOP = 1LL << 30, HALF = 1LL << 29, QTR = 1LL << 28;
    int bi = 0, nb = blen * 8;
    auto next_bit = [&]() -> int64_t {
        if (bi < nb) {
            int bit = (buf[bi >> 3] >> (7 - (bi & 7))) & 1;
            bi++;
            return bit;
        }
        return 0;
    };
    int64_t val = 0;
    for (int i = 0; i < 30; i++) val = (val << 1) | next_bit();
    int64_t lo = 0, hi = TOP - 1;
    for (int i = 0; i < n_syms; i++) {
        int64_t rng = hi - lo + 1;
        int64_t scaled = ((val - lo + 1) * CDF_TOT - 1) / rng;
        int l = 0, r = N_SYM - 1;
        while (l < r) {
            int mid = (l + r + 1) >> 1;
            if (cdf[mid] <= scaled) l = mid; else r = mid - 1;
        }
        out[i] = (int16_t)(l - QMAX);
        hi = lo + (rng * cdf[l + 1]) / CDF_TOT - 1;
        lo = lo + (rng * cdf[l]) / CDF_TOT;
        for (;;) {
            if (hi < HALF) {
            } else if (lo >= HALF) {
                val -= HALF; lo -= HALF; hi -= HALF;
            } else if (lo >= QTR && hi < 3 * QTR) {
                val -= QTR; lo -= QTR; hi -= QTR;
            } else break;
            lo <<= 1;
            hi = (hi << 1) | 1;
            val = (val << 1) | next_bit();
        }
    }
}

// ---------------- Layout zh-l1-1 Phoneme Tables & Mandarin Pinyin Frontend ----------------
// 0:<pad> 1:<bos> 2:<eos> 3:<sp> 4:<unk> 5:_ 6:? 7:!
// 8..28 : b p m f d t n l g k h j q x zh ch sh r z c s
// 29..36: a o e i u v ii iii
// 37    : ng
static const char* const SYMS[VOCAB] = {
    "<pad>","<bos>","<eos>","<sp>","<unk>","_","?","!",
    "b","p","m","f","d","t","n","l","g","k","h","j","q","x","zh","ch","sh","r","z","c","s",
    "a","o","e","i","u","v","ii","iii",
    "ng"
};
enum {
    ID_PAD=0, ID_BOS=1, ID_EOS=2, ID_SP=3, ID_UNK=4, ID_PAU=5, ID_Q=6, ID_EX=7,
    ID_B=8, ID_P=9, ID_M=10, ID_F=11, ID_D=12, ID_T=13, ID_N=14, ID_L=15,
    ID_G=16, ID_K=17, ID_H=18, ID_J=19, ID_QX=20, ID_X=21,
    ID_ZH=22, ID_CH=23, ID_SH=24, ID_R=25, ID_Z=26, ID_C=27, ID_S=28,
    ID_A=29, ID_O=30, ID_E=31, ID_I=32, ID_U=33, ID_V=34, ID_II=35, ID_III=36,
    ID_NG=37
};

static bool is_break_id(int id) { return id == ID_BOS || id == ID_EOS || id == ID_SP || id == ID_PAU || id == ID_Q || id == ID_EX; }
static bool is_major_break(int id) { return id == ID_PAU || id == ID_EOS || id == ID_Q || id == ID_EX; }
static bool is_initial_id(int id) { return id >= ID_B && id <= ID_S; }
static bool is_vowel_id(int id) { return id >= ID_A && id <= ID_III; }

static bool has_kanji_or_alnum(const char*) { return false; }  // Chinese frontend: no external G2P chaining

static int sym_id(const char* s) {
    for (int i = 0; i < VOCAB; i++) if (std::strcmp(SYMS[i], s) == 0) return i;
    return -1;
}

// pinyin final spelling -> phone sequence + nucleus offset (must match cn_frontend.FINALS)
struct FinalDef { const char* name; const char* phones; int nuc; };
static const FinalDef FINALS[] = {
    {"a","a",0},{"o","o",0},{"e","e",0},{"i","i",0},{"u","u",0},{"v","v",0},
    {"ai","a i",0},{"ei","e i",0},{"ao","a o",0},{"ou","o u",0},
    {"an","a n",0},{"en","e n",0},{"ang","a ng",0},{"eng","e ng",0},{"ong","o ng",0},
    {"ia","i a",1},{"ie","i e",1},{"iao","i a o",1},{"iu","i o u",1},
    {"ian","i e n",1},{"in","i n",0},{"iang","i a ng",1},{"ing","i ng",0},{"iong","i o ng",1},
    {"ua","u a",1},{"uo","u o",1},{"uai","u a i",1},{"ui","u e i",1},
    {"uan","u a n",1},{"un","u e n",1},{"uang","u a ng",1},{"ueng","u e ng",1},
    {"ve","v e",1},{"van","v e n",1},{"vn","v n",0},{"er","e r",0}
};
static const char* const INITS[] = {"zh","ch","sh","b","p","m","f","d","t","n","l","g","k","h","j","q","x","r","z","c","s"};
struct SylMap { const char* from; const char* to; };
static const SylMap YMAP[] = {
    {"yi","i"},{"ya","ia"},{"ye","ie"},{"yao","iao"},{"you","iu"},{"yan","ian"},{"yin","in"},
    {"yang","iang"},{"ying","ing"},{"yong","iong"},{"yo","o"},
    {"yu","v"},{"yue","ve"},{"yuan","van"},{"yun","vn"}
};
static const SylMap WMAP[] = {
    {"wu","u"},{"wa","ua"},{"wo","uo"},{"wai","uai"},{"wei","ui"},{"wan","uan"},
    {"wen","un"},{"wang","uang"},{"weng","ueng"}
};
static const char* const ZERO_FINALS[] = {"a","o","e","ai","ei","ao","ou","an","en","ang","eng","er"};

static int split_phones(const char* sp, int out[8]) {
    int n = 0;
    while (*sp) {
        while (*sp == ' ') sp++;
        if (!*sp) break;
        char b[8]; int k = 0;
        while (*sp && *sp != ' ' && k < 7) b[k++] = *sp++;
        b[k] = 0;
        out[n++] = sym_id(b);
    }
    return n;
}

static bool syllable_to_ids(const char* base, int tone, Vec<int>& ids, Vec<int>& pit) {
    char ini[4] = {0}, fin[8] = {0};
    bool mapped = false;
    for (const auto& m : YMAP) if (std::strcmp(base, m.from) == 0) { std::strcpy(fin, m.to); mapped = true; break; }
    if (!mapped) for (const auto& m : WMAP) if (std::strcmp(base, m.from) == 0) { std::strcpy(fin, m.to); mapped = true; break; }
    if (!mapped) for (const auto& z : ZERO_FINALS) if (std::strcmp(base, z) == 0) { std::strcpy(fin, base); mapped = true; break; }
    if (!mapped) {
        for (const auto& c : INITS) {
            size_t n = std::strlen(c);
            if (std::strncmp(base, c, n) == 0) { std::strcpy(ini, c); std::strcpy(fin, base + n); break; }
        }
        if ((ini[0] == 'j' || ini[0] == 'q' || ini[0] == 'x') && ini[1] == 0 && fin[0] == 'u') fin[0] = 'v';
    }
    const FinalDef* fd = nullptr;
    for (const auto& f : FINALS) if (std::strcmp(f.name, fin) == 0) { fd = &f; break; }
    if (!fd) return false;
    int toks[8]; int n = split_phones(fd->phones, toks);
    int nuc = fd->nuc;
    // apical vowels: zi/ci/si -> iii ; zhi/chi/shi/ri -> ii
    if (n == 1 && toks[0] == ID_I) {
        if (ini[0] == 'z' || ini[0] == 'c' || ini[0] == 's') { toks[0] = ID_III; }
        else if (ini[0] != 0 && (std::strcmp(ini, "zh") == 0 || std::strcmp(ini, "ch") == 0 || std::strcmp(ini, "sh") == 0 || std::strcmp(ini, "r") == 0)) { toks[0] = ID_II; }
    }
    if (ini[0] != 0) {
        int ii = sym_id(ini); if (ii < 0) return false;
        ids.push(ii); pit.push(tone);
        nuc += 1;
    }
    for (int k = 0; k < n; k++) { ids.push(toks[k]); pit.push(tone); }
    return true;
}

// Input: whitespace-separated pinyin tokens with tone digit, e.g. "jin1 tian1 tian1 qi4 bu4 cuo4 , wo3 men5 ."
// Punctuation: , . _ -> pause; ? -> question; ! -> exclamation; | -> short space
static bool text_to_ids_pit(const char* input, Vec<int>& ids, Vec<int>& pit) {
    ids.push(ID_BOS); pit.push(0);
    const char* p = input;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        char tok[32]; int n = 0;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && n < 31) tok[n++] = (char)((*p >= 'A' && *p <= 'Z') ? *p - 'A' + 'a' : *p), p++;
        tok[n] = 0;
        if (std::strcmp(tok, ",") == 0 || std::strcmp(tok, ".") == 0 || std::strcmp(tok, "_") == 0 || std::strcmp(tok, ";") == 0) {
            ids.push(ID_PAU); pit.push(0);
        } else if (std::strcmp(tok, "?") == 0) {
            ids.push(ID_Q); pit.push(0);
        } else if (std::strcmp(tok, "!") == 0) {
            ids.push(ID_EX); pit.push(0);
        } else if (std::strcmp(tok, "|") == 0 || std::strcmp(tok, "<sp>") == 0) {
            ids.push(ID_SP); pit.push(0);
        } else {
            int L = (int)std::strlen(tok);
            if (L < 2 || tok[L - 1] < '1' || tok[L - 1] > '5') return false;
            int tone = tok[L - 1] - '0';
            tok[L - 1] = 0;
            if (!syllable_to_ids(tok, tone, ids, pit)) return false;
        }
    }
    ids.push(ID_EOS); pit.push(0);
    return true;
}

// ---------------- Zero-Byte Chinese Articulatory (38x24), duration (38) & Prosody_v2 (Lx16) ----------------
static void build_articulatory(float art[VOCAB][N_ART]) {
    std::memset(art, 0, sizeof(float) * VOCAB * N_ART);
    struct VD { int id; float h, bk, rd, ap, hi; };
    static const VD VOW[] = {
        {ID_A, 0.0f,0.75f,0.0f,0.0f,0.0f}, {ID_O, 0.45f,0.85f,1.0f,0.0f,0.0f}, {ID_E, 0.45f,0.40f,0.0f,0.0f,0.0f},
        {ID_I, 1.0f,0.05f,0.0f,0.0f,1.0f}, {ID_U, 1.0f,1.0f,1.0f,0.0f,1.0f}, {ID_V, 1.0f,0.05f,1.0f,0.0f,1.0f},
        {ID_II, 1.0f,0.25f,0.0f,1.0f,1.0f}, {ID_III, 1.0f,0.50f,0.0f,1.0f,1.0f}
    };
    for (const auto& v : VOW) {
        art[v.id][0] = 1.0f; art[v.id][1] = v.h; art[v.id][2] = v.bk; art[v.id][3] = v.rd; art[v.id][4] = v.ap; art[v.id][21] = v.hi;
        if (v.id == ID_II || v.id == ID_III) art[v.id][9] = 0.5f;
    }
    struct CD { int id; int stop, affr, fric, nasal, liq, aspir, sonor, retro, pal, sib, labiod, velar, alv, labial; };
    static const CD CONS[] = {
        {ID_B,1,0,0,0,0,0,0,0,0,0,0,0,0,1}, {ID_P,1,0,0,0,0,1,0,0,0,0,0,0,0,1}, {ID_M,0,0,0,1,0,0,1,0,0,0,0,0,0,1},
        {ID_F,0,0,1,0,0,0,0,0,0,0,1,0,0,1}, {ID_D,1,0,0,0,0,0,0,0,0,0,0,0,1,0}, {ID_T,1,0,0,0,0,1,0,0,0,0,0,0,1,0},
        {ID_N,0,0,0,1,0,0,1,0,0,0,0,0,1,0}, {ID_L,0,0,0,0,1,0,1,0,0,0,0,0,1,0}, {ID_G,1,0,0,0,0,0,0,0,0,0,0,1,0,0},
        {ID_K,1,0,0,0,0,1,0,0,0,0,0,1,0,0}, {ID_H,0,0,1,0,0,0,0,0,0,0,0,1,0,0}, {ID_J,0,1,0,0,0,0,0,0,1,1,0,0,0,0},
        {ID_QX,0,1,0,0,0,1,0,0,1,1,0,0,0,0}, {ID_X,0,0,1,0,0,0,0,0,1,1,0,0,0,0}, {ID_ZH,0,1,0,0,0,0,0,1,0,1,0,0,0,0},
        {ID_CH,0,1,0,0,0,1,0,1,0,1,0,0,0,0}, {ID_SH,0,0,1,0,0,0,0,1,0,1,0,0,0,0}, {ID_R,0,0,0,0,1,0,1,1,0,0,0,0,0,0},
        {ID_Z,0,1,0,0,0,0,0,0,0,1,0,0,1,0}, {ID_C,0,1,0,0,0,1,0,0,0,1,0,0,1,0}, {ID_S,0,0,1,0,0,0,0,0,0,1,0,0,1,0},
        {ID_NG,0,0,0,1,0,0,1,0,0,0,0,1,0,0}
    };
    for (const auto& c : CONS) {
        art[c.id][23] = 1.0f; art[c.id][12] = (float)c.stop; art[c.id][13] = (float)c.affr; art[c.id][14] = (float)c.fric;
        art[c.id][11] = (float)c.nasal; art[c.id][15] = (float)c.liq; art[c.id][16] = (float)c.aspir; art[c.id][17] = (float)c.sonor;
        art[c.id][5] = (float)c.retro; art[c.id][6] = (float)c.pal; art[c.id][7] = (float)c.sib; art[c.id][20] = (float)c.labiod;
        art[c.id][10] = (float)c.velar; art[c.id][9] = (float)c.alv; art[c.id][8] = (float)c.labial;
        art[c.id][22] = (c.velar || c.pal) ? 1.0f : 0.0f;
        art[c.id][19] = (c.id == ID_NG) ? 0.0f : 1.0f;
        art[c.id][18] = (c.id == ID_N || c.id == ID_NG || c.id == ID_R) ? 1.0f : 0.0f;
    }
    for (int i = 0; i < VOCAB; i++) {
        float s = 0; for (int j = 0; j < N_ART; j++) s += art[i][j] * art[i][j];
        float nm = std::sqrt(s);
        if (nm > 1e-6f) for (int j = 0; j < N_ART; j++) art[i][j] /= nm;
    }
}

static void expand_base_dur(const float base[N_BASE], float out[VOCAB]) {
    for (int i = 0; i < VOCAB; i++) out[i] = base[i];
}

struct Syl { int s, e, nuc; };

static void parse_syllables(const int* ids, int L, Vec<Syl>& out) {
    int i = 0;
    while (i < L) {
        if (is_break_id(ids[i])) { i++; continue; }
        int start = i;
        bool has_ini = is_initial_id(ids[i]);
        int j = has_ini ? i + 1 : i;
        int bestLen = 0, bestNuc = 0;
        for (const auto& fp : FINALS) {
            int toks[8]; int n = split_phones(fp.phones, toks);
            if (n > bestLen && j + n <= L) {
                bool ok = true;
                for (int k = 0; k < n; k++) if (ids[j + k] != toks[k]) { ok = false; break; }
                if (ok) { bestLen = n; bestNuc = fp.nuc; }
            }
        }
        if (bestLen == 0) { out.push({start, i + 1, i}); i++; continue; }
        int nuc_idx = has_ini ? (start + 1 + bestNuc) : (start + bestNuc);
        out.push({start, j + bestLen, nuc_idx});
        i = j + bestLen;
    }
}

static void compute_prosody_v2(const int* ids, const int* pit, int L, float* feat) {
    std::memset(feat, 0, (size_t)L * N_PROS * sizeof(float));
    if (L <= 0) return;
    Vec<Syl> syls; parse_syllables(ids, L, syls);
    float is_q = 0.0f;
    for (int i = 0; i < L; i++) if (ids[i] == ID_Q) is_q = 1.0f;
    float denom = (L > 1) ? (float)(L - 1) : 1.0f;

    Vec<int> ph_s, ph_e;
    int cur = -1, prev_end = 0;
    for (int k = 0; k < syls.n; k++) {
        bool has_break = false;
        for (int t = prev_end; t < syls[k].s; t++) if (is_break_id(ids[t])) { has_break = true; break; }
        if (cur >= 0 && has_break) { ph_s.push(cur); ph_e.push(k); cur = -1; }
        if (cur < 0) cur = k;
        prev_end = syls[k].e;
    }
    if (cur >= 0) { ph_s.push(cur); ph_e.push(syls.n); }

    for (int pi = 0; pi < ph_s.n; pi++) {
        int a = ph_s[pi], b = ph_e[pi], nph = b - a;
        for (int pos = 0; pos < nph; pos++) {
            const Syl& sy = syls[a + pos];
            int tone = 0; int tv = pit[sy.nuc]; if (tv >= 0 && tv <= 5) tone = tv;
            int nxt = (sy.e < L && is_break_id(ids[sy.e])) ? ids[sy.e] : -1;
            float phrase_final = (pos == nph - 1) ? 1.0f : 0.0f;
            float strong = (phrase_final > 0.5f && (nxt == ID_PAU || nxt == ID_Q || nxt == ID_EX || nxt == ID_EOS)) ? 1.0f : 0.0f;
            for (int t = sy.s; t < sy.e; t++) {
                float* f = feat + t * N_PROS;
                if (tone >= 1 && tone <= 5) f[tone - 1] = 1.0f;
                f[5] = (t == sy.nuc) ? 1.0f : 0.0f;
                f[6] = (t == sy.s) ? 1.0f : 0.0f;
                f[7] = (float)t / denom;
                f[8] = std::exp(-(float)(L - 1 - t) / 4.0f);
                f[9] = std::exp(-(float)t / 4.0f);
                f[10] = phrase_final; f[11] = strong;
                f[12] = (pos == 0) ? 1.0f : 0.0f;
                f[13] = is_q;
                f[14] = (nph > 1) ? (float)pos / (float)(nph - 1) : 0.0f;
                f[15] = std::exp(-(float)(nph - 1 - pos) / 2.0f);
            }
        }
    }
    for (int t = 0; t < L; t++) {
        if (is_break_id(ids[t])) {
            float* f = feat + t * N_PROS;
            f[7] = (float)t / denom;
            f[8] = std::exp(-(float)(L - 1 - t) / 4.0f);
            f[9] = std::exp(-(float)t / 4.0f);
            f[13] = is_q;
        }
    }
}

struct ArchCfg { bool sep; int D, eh, dh, el, dl, ek, dk, gb_r, ch, cn, n_phase; };

struct Model {
    ArchCfg c;
    float durb[2], f0_bias, f0_tau[2];
    float mcep_mean[48], glottal_phase[16], f0_lin[N_PROS * 3], dur_lin[N_PROS * 2];
    float base_dur[N_BASE];
    Vec<float> in_proj, dw, w1, w2, edw, ew1, ew2, ddw, dw1, dw2, gb_u, gb_v, pos, out_v, out_n, dur_w, f0_h, f0_d;

    bool load_mem(const uint8_t* raw, int sz) {
        if (!raw || sz < 32) return false;
        const uint8_t* data = raw;
        if (std::memcmp(data, "K2FN", 4) != 0) return false;
        int aid = data[4];
        if (aid < 0 || aid >= 6) return false;
        static const ArchCfg FN_CFG[6] = {
            {false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 16}, // 0: S1_20kb_dense_d24 (ja)
            {true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 16}, // 1: S2_20kb_sep_d22 (ja)
            {false, 22, 42, 42, 4, 8, 7, 7, 5, 22, 12, 16}, // 2: S3_15kb_dense_d22 (ja)
            {false, 48, 96, 96, 4, 8, 7, 7, 8, 24, 12, 16}, // 3: cn_probe (zh-l1-1)
            {true,  32, 48, 96, 4, 8, 5, 7, 8, 24, 12, 16}, // 4: cn_probe_s
            {false, 80, 160, 160, 6, 10, 7, 7, 12, 32, 16, 16}, // 5: cn_probe_l
        };
        c = FN_CFG[aid];

        int at = 5;
        durb[0] = f16_to_f32(rd_u16(data, at));
        durb[1] = f16_to_f32(rd_u16(data, at));
        f0_bias = f16_to_f32(rd_u16(data, at));
        f0_tau[0] = (float)(int8_t)data[at++] * (4.0f / 127.0f);
        f0_tau[1] = (float)(int8_t)data[at++] * (4.0f / 127.0f);
        unpack_i8(data, at, mcep_mean, c.ch + c.cn);
        unpack_i8(data, at, glottal_phase, c.n_phase);
        unpack_i8(data, at, f0_lin, N_PROS * 3);
        unpack_i8(data, at, dur_lin, N_PROS * 2);

        // Tensor descriptor list in exact export_bytes order
        struct TDesc { float* dst; int d0, d1, d2, dim; };
        int D = c.D, eh = c.eh, dh = c.dh, nl = c.el + c.dl;
        in_proj.resize((N_ART + N_PROS) * D);
        gb_u.resize(nl * 2 * c.gb_r); gb_v.resize(c.gb_r * D); pos.resize(4 * D);
        out_v.resize(D * c.ch); out_n.resize(D * c.cn);
        dur_w.resize(D * 2); f0_h.resize(D * 3); f0_d.resize(D);
        Vec<TDesc> ts;
        ts.push({base_dur, N_BASE, 1, 1, -1});
        ts.push({in_proj.d, N_ART + N_PROS, D, 1, 0});
        if (c.sep) {
            edw.resize(D * c.ek); ew1.resize(D * eh); ew2.resize(eh * D);
            ddw.resize(D * c.dk); dw1.resize(D * dh); dw2.resize(dh * D);
            ts.push({edw.d, D, 1, c.ek, 2}); ts.push({ew1.d, D, eh, 1, -1}); ts.push({ew2.d, eh, D, 1, 0});
            ts.push({ddw.d, D, 1, c.dk, 2}); ts.push({dw1.d, D, dh, 1, -1}); ts.push({dw2.d, dh, D, 1, 0});
        } else {
            dw.resize(D * c.dk); w1.resize(D * dh); w2.resize(dh * D);
            ts.push({dw.d, D, 1, c.dk, 2}); ts.push({w1.d, D, dh, 1, -1}); ts.push({w2.d, dh, D, 1, 0});
        }
        ts.push({gb_u.d, nl * 2, c.gb_r, 1, -1}); ts.push({gb_v.d, c.gb_r, D, 1, -1});
        ts.push({pos.d, 4, D, 1, -1});
        ts.push({out_v.d, D, c.ch, 1, 0}); ts.push({out_n.d, D, c.cn, 1, 0});
        ts.push({dur_w.d, D, 2, 1, 0}); ts.push({f0_h.d, D, 3, 1, 0}); ts.push({f0_d.d, D, 1, 1, -1});

        // Read per-tensor / per-channel int8 log_steps
        Vec<int> sc_off;
        Vec<float> scales;
        int n_syms = 0;
        for (int t = 0; t < ts.n; t++) {
            sc_off.push(scales.n);
            int nsc = (ts[t].dim < 0) ? 1 : (ts[t].dim == 0 ? ts[t].d1 * ts[t].d2 : ts[t].d0 * ts[t].d1);
            for (int k = 0; k < nsc; k++) scales.push(std::exp((float)(int8_t)data[at++] * LOG_STEP_B));
            n_syms += ts[t].d0 * ts[t].d1 * ts[t].d2;
        }
        uint8_t p0_b = data[at++], beta_b = data[at++];
        int64_t cdf[N_SYM + 1];
        build_cdf(p0_b, beta_b, cdf);
        Vec<int16_t> syms; syms.resize(n_syms);
        range_decode(data + at, sz - at, n_syms, cdf, syms.d);

        int sp = 0;
        for (int t = 0; t < ts.n; t++) {
            const TDesc& td = ts[t];
            const float* sc = scales.d + sc_off[t];
            int cnt = td.d0 * td.d1 * td.d2;
            for (int idx = 0; idx < cnt; idx++) {
                float s;
                if (td.dim < 0) s = sc[0];
                else if (td.dim == 0) s = sc[idx % (td.d1 * td.d2)];
                else s = sc[idx / td.d2]; // dim == 2 -> (d0, 1, d2) -> channel idx / d2
                td.dst[idx] = (float)syms[sp++] * s;
            }
        }
        return true;
    }

#ifndef AWA_WASM
    bool load(const char* path) {
        FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        Vec<uint8_t> data; data.resize((int)sz);
        if ((long)std::fread(data.d, 1, (size_t)sz, fp) != sz) { std::fclose(fp); return false; }
        std::fclose(fp);
        return load_mem(data.d, (int)sz);
    }
#endif
};

// ---------------- Neural Forward Pass (ConvNeXt Stack + Dual-Scale F0 + Mel-DCT) ----------------
static void rms_norm(float* x, int T, int D) {
    for (int t = 0; t < T; t++) {
        float* v = x + t * D;
        float s = 0.0f;
        for (int d = 0; d < D; d++) s += v[d] * v[d];
        float inv = 1.0f / std::sqrt(s / (float)D + 1.2e-7f);
        for (int d = 0; d < D; d++) v[d] *= inv;
    }
}

static void run_stack(float* h, int T, int D, int H, int ksz, int loop_off, int loops, int n_loops,
                      const float* gb, const float* dw, const float* w1, const float* w2) {
    Vec<float> r, c, a;
    r.resize(T * D); c.resize(T * D); a.resize(H);
    int hk = ksz / 2;
    for (int l = 0; l < loops; l++) {
        int dil = 1 << (l % 3);
        const float* g = gb + (loop_off + l) * D;
        const float* b = gb + (n_loops + loop_off + l) * D;
        for (int t = 0; t < T; t++) {
            const float* ht = h + t * D;
            float s = 0.0f;
            for (int d = 0; d < D; d++) s += ht[d] * ht[d];
            float inv = 1.0f / std::sqrt(s / (float)D + 1.2e-7f);
            float* rt = r.d + t * D;
            for (int d = 0; d < D; d++) rt[d] = ht[d] * inv * (1.0f + g[d]) + b[d];
        }
        for (int t = 0; t < T; t++) {
            float* ct = c.d + t * D;
            for (int d = 0; d < D; d++) {
                float acc = 0.0f;
                const float* dwd = dw + d * ksz;
                for (int j = 0; j < ksz; j++) {
                    int s = t + (j - hk) * dil;
                    if (s >= 0 && s < T) acc += r[s * D + d] * dwd[j];
                }
                ct[d] = acc;
            }
            for (int j = 0; j < H; j++) {
                float acc = 0.0f;
                for (int d = 0; d < D; d++) acc += ct[d] * w1[d * H + j];
                a[j] = acc > 0.0f ? acc : 0.0f;
            }
            float* ht = h + t * D;
            for (int d = 0; d < D; d++) {
                float acc = 0.0f;
                for (int j = 0; j < H; j++) acc += a[j] * w2[j * D + d];
                ht[d] += acc;
            }
        }
    }
    rms_norm(h, T, D);
}

// Fast inline float exp & sincos (< 1e-6 relative error, zero libm/JS overhead on both Native & WASM!)
static inline float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) return 1e35f;
    float kd = std::floor(x * 1.44269504f + 0.5f);
    int k = (int)kd;
    float r = x - kd * 0.69314718f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float sc; std::memcpy(&sc, &bits, 4);
    return p * sc;
}

static inline void fast_sincosf(float x, float& s_out, float& c_out) {
    float kd = std::floor(x * 0.63661977f + 0.5f);
    int q = ((int)(int64_t)kd) & 3;
    float r = (x - kd * 1.57079637f) + kd * 4.371139e-8f;
    float r2 = r * r;
    float sv = r * (1.0f + r2 * (-0.16666667f + r2 * (0.00833333f - r2 * 0.0001984127f)));
    float cv = 1.0f + r2 * (-0.5f + r2 * (0.04166667f - r2 * 0.0013888889f));
    if (q == 0)      { s_out =  sv; c_out =  cv; }
    else if (q == 1) { s_out =  cv; c_out = -sv; }
    else if (q == 2) { s_out = -sv; c_out = -cv; }
    else             { s_out = -cv; c_out =  sv; }
}

#if AWA_VOCODER_TIER == 3
// ---------------- Tier 3 (HQ): Fast Precomputed Real-FFT (N/2-pt Complex) & 24kHz Vocoder ----------------
struct RealFFTPlan {
    int N, M;
    uint16_t bitrev[256];
    float tw_r[256], tw_i[256];
    float rtw_r[256], rtw_i[256];

    void init(int n) {
        N = n; M = n / 2;
        int bits = 0; for (int t = M; t > 1; t >>= 1) bits++;
        for (int i = 0; i < M; i++) {
            int r = 0, x = i;
            for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
            bitrev[i] = (uint16_t)r;
        }
        for (int k = 0; k < M; k++) {
            double ang = -2.0 * PI * k / (double)M;
            tw_r[k] = (float)std::cos(ang);
            tw_i[k] = (float)std::sin(ang);
            double rang = -2.0 * PI * k / (double)N;
            rtw_r[k] = (float)std::cos(rang);
            rtw_i[k] = (float)std::sin(rang);
        }
    }

    void cfft(float* re, float* im, bool inv) const {
        for (int i = 0; i < M; i++) {
            int j = bitrev[i];
            if (i < j) {
                float tr = re[i]; re[i] = re[j]; re[j] = tr;
                float ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        for (int len = 2; len <= M; len <<= 1) {
            int half = len >> 1;
            int step = M / len;
            for (int i = 0; i < M; i += len) {
                int tw = 0;
                for (int j = 0; j < half; j++, tw += step) {
                    float wr = tw_r[tw], wi = inv ? -tw_i[tw] : tw_i[tw];
                    int u = i + j, v = u + half;
                    float tr = re[v] * wr - im[v] * wi;
                    float ti = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - tr; im[v] = im[u] - ti;
                    re[u] += tr; im[u] += ti;
                }
            }
        }
        if (inv) {
            float s = 1.0f / (float)M;
            for (int i = 0; i < M; i++) { re[i] *= s; im[i] *= s; }
        }
    }

    void rfft(const float* in, float* out_r, float* out_i) const {
        float zr[256], zi[256];
        for (int k = 0; k < M; k++) { zr[k] = in[2 * k]; zi[k] = in[2 * k + 1]; }
        cfft(zr, zi, false);
        out_r[0] = zr[0] + zi[0]; out_i[0] = 0.0f;
        out_r[M] = zr[0] - zi[0]; out_i[M] = 0.0f;
        for (int k = 1; k < M; k++) {
            int mk = M - k;
            float er = 0.5f * (zr[k] + zr[mk]), ei = 0.5f * (zi[k] - zi[mk]);
            float or_ = 0.5f * (zi[k] + zi[mk]), oi = 0.5f * (zr[mk] - zr[k]);
            float wr = rtw_r[k], wi = rtw_i[k];
            float tr = or_ * wr - oi * wi, ti = or_ * wi + oi * wr;
            out_r[k] = er + tr; out_i[k] = ei + ti;
        }
    }

    void irfft(const float* in_r, const float* in_i, float* out) const {
        float zr[256], zi[256];
        zr[0] = 0.5f * (in_r[0] + in_r[M]);
        zi[0] = 0.5f * (in_r[0] - in_r[M]);
        for (int k = 1; k < M; k++) {
            int mk = M - k;
            float er = 0.5f * (in_r[k] + in_r[mk]), ei = 0.5f * (in_i[k] - in_i[mk]);
            float dr = 0.5f * (in_r[k] - in_r[mk]), di = 0.5f * (in_i[k] + in_i[mk]);
            float wr = rtw_r[k], wi = -rtw_i[k];
            float or_ = dr * wr - di * wi, oi = dr * wi + di * wr;
            zr[k] = er - oi; zi[k] = ei + or_;
        }
        cfft(zr, zi, true);
        for (int k = 0; k < M; k++) { out[2 * k] = zr[k]; out[2 * k + 1] = zi[k]; }
    }

    // Compute minimum-phase Hilbert phase ci[0..M] from clamped logmag[0..M] (linear operator!)
    void minphase_phase(const float* logmag, float* lm_clamped, float* ci_out) const {
        float zero[257], cep[512], cr[257];
        for (int k = 0; k <= M; k++) {
            float v = logmag[k];
            lm_clamped[k] = v < -14.0f ? -14.0f : (v > 6.0f ? 6.0f : v);
            zero[k] = 0.0f;
        }
        irfft(lm_clamped, zero, cep);
        for (int k = 1; k < M; k++) cep[k] *= 2.0f;
        for (int k = M + 1; k < N; k++) cep[k] = 0.0f;
        rfft(cep, cr, ci_out);
    }

    void minphase_resp(const float* logmag, float* hr, float* hi) const {
        float lm[257], ci[257];
        minphase_phase(logmag, lm, ci);
        for (int k = 0; k <= M; k++) {
            float g = fast_expf(lm[k]);
            float s, c; fast_sincosf(ci[k], s, c);
            hr[k] = g * c;
            hi[k] = (k == 0 || k == M) ? 0.0f : (g * s);
        }
    }
};

static void vocode_pcm(const float* logf0, const float* spec_h, const float* spec_n, int T,
                       const float* phase, int n_phase, int end0, int end1, Vec<float>& pcm) {
    static bool plans_inited = false;
    static RealFFTPlan plan_h, plan_n;
    static float win_h[N_FFT_H], win_n[N_FFT_N];
    if (!plans_inited) {
        plan_h.init(N_FFT_H); plan_n.init(N_FFT_N);
        for (int i = 0; i < N_FFT_H; i++) win_h[i] = (float)(0.5 - 0.5 * std::cos(2.0 * PI * i / N_FFT_H));
        for (int i = 0; i < N_FFT_N; i++) win_n[i] = (float)(0.5 - 0.5 * std::cos(2.0 * PI * i / N_FFT_N));
        plans_inited = true;
    }

    int n_samp = T * HOP;
    Vec<float> sh_adj, sn_adj;
    if (g_style.breath > 0.0f) {
        // Power-preserving harmonic->noise redistribution above 800 Hz.
        // Enforces a minimum noise fraction s_min(f) while keeping per-bin energy constant
        // (no dropouts, no extra hiss: total spectrum stays identical to the raw vocoder).
        sh_adj.resize(T * N_BINS_H); sn_adj.resize(T * N_BINS_N);
        Vec<float> lns_v; lns_v.resize(N_BINS_N); float* lns = lns_v.d;
        for (int b = 0; b < N_BINS_N; b++) {
            float f = 12000.0f * (float)b / (float)(N_BINS_N - 1);
            float w = f <= 800.0f ? 0.0f : (f >= 3000.0f ? 1.0f : (f - 800.0f) / (3000.0f - 800.0f));
            float smin = g_style.breath * w * w * (3.0f - 2.0f * w);
            if (smin > 0.85f) smin = 0.85f;
            lns[b] = smin > 1e-4f ? (float)std::log(smin) : -20.0f;
        }
        for (int tt = 0; tt < T; tt++) {
            const float* sh = spec_h + (size_t)tt * N_BINS_H;
            const float* sn = spec_n + (size_t)tt * N_BINS_N;
            float* dh = sh_adj.d + (size_t)tt * N_BINS_H;
            float* dn = sn_adj.d + (size_t)tt * N_BINS_N;
            for (int b = 0; b < N_BINS_H; b++) {
                int nb = b >> 1;
                float h = sh[b], n = sn[nb];
                float d2 = 2.0f * (h - n);
                // log(H^2 + N^2) = 2*max + log1p(exp(-|d2|))
                float mx = h > n ? h : n;
                float tot = 2.0f * mx + (float)std::log(1.0f + (float)std::exp(-(d2 < 0 ? -d2 : d2)));
                // current noise share = 1/(1+exp(2*(h-n)))
                float e = d2 > 20.0f ? 1.0f : (d2 < -20.0f ? 0.0f : (float)std::exp(d2));
                float s_cur = 1.0f / (1.0f + e);
                float smin = (float)std::exp((double)lns[nb]);
                float sp = s_cur > smin ? s_cur : smin;
                float h_new = 0.5f * (tot + (float)std::log(1.0f - sp));
                float n_new = 0.5f * (tot + (float)std::log(sp));
                dh[b] = h_new;
                if ((b & 1) == 0) dn[nb] = n_new;
            }
            for (int b = 1; b < N_BINS_N; b++) {
                int hb = b << 1;
                float h = sh[hb], n = sn[b];
                float d2 = 2.0f * (h - n);
                float mx = h > n ? h : n;
                float tot = 2.0f * mx + (float)std::log(1.0f + (float)std::exp(-(d2 < 0 ? -d2 : d2)));
                float e = d2 > 20.0f ? 1.0f : (d2 < -20.0f ? 0.0f : (float)std::exp(d2));
                float s_cur = 1.0f / (1.0f + e);
                float smin = (float)std::exp((double)lns[b]);
                float sp = s_cur > smin ? s_cur : smin;
                dn[b] = 0.5f * (tot + (float)std::log(sp));
            }
        }
        spec_h = sh_adj.d; spec_n = sn_adj.d;
    }
    Vec<float> f0_log, pulse, out, acc, wsum, pad;
    f0_log.resize(T); pulse.resize(n_samp); out.resize(n_samp);
    for (int t = 0; t < T; t++) {
        double hz = 200.0 * std::exp((double)logf0[t]);
        if (hz < 50.0) hz = 50.0; else if (hz > 1100.0) hz = 1100.0;
        f0_log[t] = (float)std::log(hz);
    }
    // Exact band-limited glottal pulse with recurrence f *= f_ratio + fast inline sincosf!
    double ph = 0.0;
    for (int t = 0; t < T; t++) {
        double a = (double)f0_log[t], b = (double)f0_log[t + 1 < T ? t + 1 : T - 1];
        double f = std::exp(a);
        double fr = std::exp((b - a) / (double)HOP);
        for (int j = 0; j < HOP; j++) {
            ph += f / (double)SR;
            ph -= std::floor(ph);
            float th = (float)(2.0 * PI * ph);
            float h = (float)(0.47 * SR / f); if (h < 1.0f) h = 1.0f;
            float nh = (float)std::floor((double)h);
            float s0, c0, s1, c1, s2, c2;
            fast_sincosf(th * 0.5f, s0, c0);
            float d = 2.0f * s0;
            fast_sincosf((nh + 0.5f) * th, s1, c1);
            fast_sincosf((nh + 1.0f) * th, s2, c2);
            float s = (std::fabs(d) < 1e-6f) ? nh : (s1 / d - 0.5f);
            pulse[t * HOP + j] = (s + (h - nh) * c2) * std::sqrt(2.0f / h);
            f *= fr;
        }
    }

    // Precompute constant anti-causal glottal phase spectrum ONCE
    float extra_ph[N_BINS_H];
    std::memset(extra_ph, 0, sizeof(extra_ph));
    for (int i = 0; i < n_phase; i++) {
        double val = (double)phase[i] / (1.0 + (double)(i + 1) / 4.0);
        double step = 2.0 * PI * (double)(i + 1) / (double)N_FFT_H;
        for (int k = 1; k < N_BINS_H - 1; k++) extra_ph[k] += (float)(2.0 * val * std::sin(step * k));
    }

    // 1. Harmonic OLA (N=512, hop=128): Hilbert-transform linearity cuts minphase FFTs by 50%!
    {
        int nhf = n_samp / 128 + 3;
        int h = N_FFT_H / 2;
        pad.resize(nhf * 128 + N_FFT_H + h); std::memset(pad.d, 0, (size_t)pad.n * sizeof(float));
        std::memcpy(pad.d + h, pulse.d, (size_t)n_samp * sizeof(float));
        acc.resize(n_samp + 2 * N_FFT_H); std::memset(acc.d, 0, (size_t)acc.n * sizeof(float));
        wsum.resize(n_samp + 2 * N_FFT_H); std::memset(wsum.d, 0, (size_t)wsum.n * sizeof(float));

        // Cache clamped logmag & Hilbert phase for current & next frame (computed ONCE per frame t!)
        float lm_cur[N_BINS_H], ph_cur[N_BINS_H], lm_nxt[N_BINS_H], ph_nxt[N_BINS_H];
        int cur_t = -1, nxt_t = -1;
        float xw[N_FFT_H], xr[N_BINS_H], xi[N_BINS_H], hr[N_BINS_H], hi[N_BINS_H], yr[N_BINS_H], yi[N_BINS_H], yw[N_FFT_H];

        for (int j = 0; j < nhf; j++) {
            int s = j < 2 * T - 1 ? j : 2 * T - 1;
            int p = s >> 1, q = ((s + 1) >> 1) < T - 1 ? ((s + 1) >> 1) : T - 1;
            if (p != cur_t) {
                if (p == nxt_t) {
                    std::memcpy(lm_cur, lm_nxt, sizeof(lm_cur));
                    std::memcpy(ph_cur, ph_nxt, sizeof(ph_cur));
                } else {
                    plan_h.minphase_phase(spec_h + (size_t)p * N_BINS_H, lm_cur, ph_cur);
                }
                cur_t = p;
            }
            if (q == p) {
                for (int k = 0; k < N_BINS_H; k++) {
                    float g = fast_expf(lm_cur[k]);
                    float sv, cv; fast_sincosf(ph_cur[k] + extra_ph[k], sv, cv);
                    hr[k] = g * cv; hi[k] = (k == 0 || k == h) ? 0.0f : (g * sv);
                }
            } else {
                if (q != nxt_t) {
                    plan_h.minphase_phase(spec_h + (size_t)q * N_BINS_H, lm_nxt, ph_nxt);
                    nxt_t = q;
                }
                for (int k = 0; k < N_BINS_H; k++) {
                    float g = fast_expf(0.5f * (lm_cur[k] + lm_nxt[k]));
                    float sv, cv; fast_sincosf(0.5f * (ph_cur[k] + ph_nxt[k]) + extra_ph[k], sv, cv);
                    hr[k] = g * cv; hi[k] = (k == 0 || k == h) ? 0.0f : (g * sv);
                }
            }

            int at = j * 128;
            const float* px = pad.d + at;
            for (int i = 0; i < N_FFT_H; i++) xw[i] = px[i] * win_h[i];
            plan_h.rfft(xw, xr, xi);
            for (int k = 0; k < N_BINS_H; k++) {
                yr[k] = xr[k] * hr[k] - xi[k] * hi[k];
                yi[k] = xr[k] * hi[k] + xi[k] * hr[k];
            }
            yi[0] = yi[h] = 0.0f;
            plan_h.irfft(yr, yi, yw);
            float* pa = acc.d + at; float* pw = wsum.d + at;
            for (int i = 0; i < N_FFT_H; i++) { float w = win_h[i]; pa[i] += yw[i] * w; pw[i] += w * w; }
        }
        for (int i = 0; i < n_samp; i++) out[i] = acc[h + i] / (wsum[h + i] > 1e-12f ? wsum[h + i] : 1e-12f);
    }

    // 2. Noise OLA (N=256, hop=64): cache minphase response ONCE per frame t (4x fewer noise filter FFTs!)
    {
        Vec<float> nsrc; nsrc.resize(n_samp);
        uint64_t st = 0;
        auto next_u = [&]() -> double {
            st += 0x9E3779B97F4A7C15ULL;
            uint64_t z = st;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return (double)((z ^ (z >> 31)) >> 11) / (double)(1ULL << 53);
        };
        for (int i = 0; i < n_samp; i += 2) {
            double u1 = next_u(), u2 = next_u();
            float r = (float)std::sqrt(-2.0 * std::log(1.0 - u1 > 1e-16 ? 1.0 - u1 : 1e-16));
            float sv, cv; fast_sincosf((float)(2.0 * PI * u2), sv, cv);
            nsrc[i] = r * cv;
            if (i + 1 < n_samp) nsrc[i + 1] = r * sv;
        }
        int nnf = n_samp / 64 + 3;
        int h = N_FFT_N / 2;
        pad.resize(nnf * 64 + N_FFT_N + h); std::memset(pad.d, 0, (size_t)pad.n * sizeof(float));
        std::memcpy(pad.d + h, nsrc.d, (size_t)n_samp * sizeof(float));
        acc.resize(n_samp + 2 * N_FFT_N); std::memset(acc.d, 0, (size_t)acc.n * sizeof(float));
        wsum.resize(n_samp + 2 * N_FFT_N); std::memset(wsum.d, 0, (size_t)wsum.n * sizeof(float));

        float xw[N_FFT_N], xr[N_BINS_N], xi[N_BINS_N], hr[N_BINS_N], hi[N_BINS_N], yr[N_BINS_N], yi[N_BINS_N], yw[N_FFT_N];
        int prev_pn = -1;
        for (int j = 0; j < nnf; j++) {
            int pn = (j < 4 * T - 1 ? j : 4 * T - 1) >> 2;
            if (pn != prev_pn) {
                plan_n.minphase_resp(spec_n + (size_t)pn * N_BINS_N, hr, hi);
                prev_pn = pn;
            }
            int at = j * 64;
            const float* px = pad.d + at;
            for (int i = 0; i < N_FFT_N; i++) xw[i] = px[i] * win_n[i];
            plan_n.rfft(xw, xr, xi);
            for (int k = 0; k < N_BINS_N; k++) {
                yr[k] = xr[k] * hr[k] - xi[k] * hi[k];
                yi[k] = xr[k] * hi[k] + xi[k] * hr[k];
            }
            yi[0] = yi[h] = 0.0f;
            plan_n.irfft(yr, yi, yw);
            float* pa = acc.d + at; float* pw = wsum.d + at;
            for (int i = 0; i < N_FFT_N; i++) { float w = win_n[i]; pa[i] += yw[i] * w; pw[i] += w * w; }
        }
        for (int i = 0; i < n_samp; i++) out[i] += acc[h + i] / (wsum[h + i] > 1e-12f ? wsum[h + i] : 1e-12f);
    }

    // Cosine fade-in/out & loudness leveling (-18 dB)
    double a = end0 * HOP / 4.0; if (a < 1.0) a = 1.0;
    double b = end1 * HOP / 4.0; if (b < 1.0) b = 1.0;
    for (int i = 0; i < n_samp; i++) {
        double t1 = ((double)i - a) / a; if (t1 < 0) t1 = 0; else if (t1 > 1) t1 = 1;
        double t2 = ((double)n_samp - b - (double)i) / b; if (t2 < 0) t2 = 0; else if (t2 > 1) t2 = 1;
        out[i] *= (float)((0.5 - 0.5 * std::cos(PI * t1)) * (0.5 - 0.5 * std::cos(PI * t2)));
    }
    int nc = n_samp / 480;
    double top = -1e9;
    Vec<double> dbs; dbs.resize(nc);
    for (int c = 0; c < nc; c++) {
        double s = 0; for (int k = 0; k < 480; k++) { double v = out[c * 480 + k]; s += v * v; }
        dbs[c] = 10.0 * std::log10(s / 480.0 + 1e-10);
        if (dbs[c] > top) top = dbs[c];
    }
    double msum = 0; int mcnt = 0;
    for (int c = 0; c < nc; c++) if (dbs[c] > top - 25.0) { msum += dbs[c]; mcnt++; }
    double mean_db = mcnt ? (msum / mcnt) : -100.0;
    double g = std::pow(10.0, (-18.0 - mean_db) / 20.0);
    if (g < 0.5) g = 0.5; else if (g > 2.5) g = 2.5;
    float gf = (float)g, pk = 0.0f;
    for (int i = 0; i < n_samp; i++) { out[i] *= gf; float av = std::fabs(out[i]); if (av > pk) pk = av; }
    if (pk > 0.97f) { float sc = 0.97f / pk; for (int i = 0; i < n_samp; i++) out[i] *= sc; }
    pcm.resize(n_samp);
    for (int i = 0; i < n_samp; i++) {
        float v = out[i]; if (v < -0.99f) v = -0.99f; else if (v > 0.99f) v = 0.99f;
        pcm[i] = v;
    }
}
#else
// ---------------- Zero-FFT Post-Processing (shared by Tier 1 APU & Tier 2 MCU) ----------------
static void postprocess_level(Vec<float>& out, int end0, int end1, Vec<float>& pcm) {
    int n_samp = out.n;
    double a = end0 * HOP / 4.0; if (a < 1.0) a = 1.0;
    double b = end1 * HOP / 4.0; if (b < 1.0) b = 1.0;
    for (int i = 0; i < n_samp; i++) {
        double t1 = ((double)i - a) / a; if (t1 < 0) t1 = 0; else if (t1 > 1) t1 = 1;
        double t2 = ((double)n_samp - b - (double)i) / b; if (t2 < 0) t2 = 0; else if (t2 > 1) t2 = 1;
        out[i] *= (float)((0.5 - 0.5 * std::cos(PI * t1)) * (0.5 - 0.5 * std::cos(PI * t2)));
    }
    int nc = n_samp / 480;
    double top = -1e9;
    Vec<double> dbs; dbs.resize(nc);
    for (int c = 0; c < nc; c++) {
        double s = 0; for (int k = 0; k < 480; k++) { double v = out[c * 480 + k]; s += v * v; }
        dbs[c] = 10.0 * std::log10(s / 480.0 + 1e-10);
        if (dbs[c] > top) top = dbs[c];
    }
    double msum = 0; int mcnt = 0;
    for (int c = 0; c < nc; c++) if (dbs[c] > top - 25.0) { msum += dbs[c]; mcnt++; }
    double mean_db = mcnt ? (msum / mcnt) : -100.0;
    double g = std::pow(10.0, (-18.0 - mean_db) / 20.0);
    if (g < 0.5) g = 0.5; else if (g > 2.5) g = 2.5;
    float gf = (float)g, pk = 0.0f;
    for (int i = 0; i < n_samp; i++) { out[i] *= gf; float av = std::fabs(out[i]); if (av > pk) pk = av; }
    if (pk > 0.97f) { float sc = 0.97f / pk; for (int i = 0; i < n_samp; i++) out[i] *= sc; }
    pcm.resize(n_samp);
    for (int i = 0; i < n_samp; i++) {
        float v = out[i]; if (v < -0.99f) v = -0.99f; else if (v > 0.99f) v = 0.99f;
        pcm[i] = v;
    }
}

static inline float eval_mel_dct(const float* z, int n_coeff, float hz, float inv_mel_max) {
    float th = (std::log1p(hz / 700.0f) * inv_mel_max) * (float)PI;
    // Chebyshev cosine recurrence: cos(k*th) = 2*c1*cos((k-1)*th) - cos((k-2)*th) (ZERO cos() inside loop!)
    float s1, c1; fast_sincosf(th, s1, c1);
    float c_prev = 1.0f, c_cur = c1;
    float acc = z[0];
    if (n_coeff > 1) acc += z[1] * c_cur;
    for (int k = 2; k < n_coeff; k++) {
        float c_nxt = 2.0f * c1 * c_cur - c_prev;
        acc += z[k] * c_nxt;
        c_prev = c_cur; c_cur = c_nxt;
    }
    return acc < -14.0f ? -14.0f : (acc > 6.0f ? 6.0f : acc);
}

#if AWA_VOCODER_TIER == 2
// ---------------- Tier 2 (MCU / Zero-FFT): 64-sample 16-bit Wavetable + Dual-SVF LFSR Noise ----------------
static void vocode_zero_fft(const float* logf0, const float* zh_all, const float* zn_all,
                            int T, int ch, int cn, const float* phase, int n_phase,
                            int end0, int end1, Vec<float>& pcm) {
    static constexpr int WT_N = 64;
    static constexpr float TWO_PI = (float)(2.0 * PI);
    float inv_mel_max = (float)(1.0 / std::log1p(12000.0 / 700.0));
    int n_samp = T * HOP;
    Vec<float> out; out.resize(n_samp);

    // Precompute 12 coarse Mel noise anchor frequencies (600 Hz .. 10800 Hz)
    static constexpr int NB = 12;
    float n_hz[NB];
    for (int b = 0; b < NB; b++) {
        float m = ((float)(b + 1) / (float)(NB + 1)) * (float)std::log1p(12000.0 / 700.0);
        n_hz[b] = 700.0f * std::expm1(m);
    }

    float wt_prev[WT_N], wt_cur[WT_N];
    std::memset(wt_prev, 0, sizeof(wt_prev));
    double ph = 0.0;
    uint32_t lfsr = 0xACE1u;
    // Unconditionally stable Dual RBJ Biquad Bandpass states (Band 1: 0.7-3.8kHz breath, Band 2: 3.8-10.5kHz sibilants)
    float x1_1 = 0, x2_1 = 0, y1_1 = 0, y2_1 = 0;
    float x1_2 = 0, x2_2 = 0, y1_2 = 0, y2_2 = 0;

    for (int t = 0; t < T; t++) {
        float f_cur = 200.0f * fast_expf(logf0[t]);
        if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
        float f_nxt = 200.0f * fast_expf(logf0[t + 1 < T ? t + 1 : T - 1]);
        if (f_nxt < 50.0f) f_nxt = 50.0f; else if (f_nxt > 1100.0f) f_nxt = 1100.0f;

        // 1. Build 64-sample single-cycle wavetable directly from harmonic Mel-DCT zh (ZERO FFT!)
        const float* zh = zh_all + t * ch;
        float h_nyq = 0.46f * (float)SR / f_cur; if (h_nyq < 1.0f) h_nyq = 1.0f;
        int n_harm = (int)h_nyq; if (n_harm > 28) n_harm = 28;
        float norm_h = std::sqrt(2.0f / h_nyq);
        std::memset(wt_cur, 0, sizeof(wt_cur));
        for (int m = 1; m <= n_harm; m++) {
            float fh = f_cur * (float)m;
            float lm = eval_mel_dct(zh, ch, fh, inv_mel_max);
            float amp = fast_expf(lm) * norm_h;
            if (amp < 1e-5f) continue;
            float gp = 0.0f;
            float bin_f = fh * ((float)N_FFT_H / (float)SR);
            for (int i = 0; i < n_phase && i < 8; i++) {
                float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                float sv, cv; fast_sincosf(TWO_PI * (float)(i + 1) * bin_f / (float)N_FFT_H, sv, cv);
                gp += 2.0f * val * sv;
            }
            float p_harm = gp + 0.14f * (float)(m * (m - 1));
            float w_step = TWO_PI * (float)m / (float)WT_N;
            float sw, cw, s0, c0;
            fast_sincosf(w_step, sw, cw);
            fast_sincosf(p_harm, s0, c0);
            float cr = c0, sr = s0;
            for (int i = 0; i < WT_N; i++) {
                wt_cur[i] += amp * cr;
                float ncr = cr * cw - sr * sw;
                sr = cr * sw + sr * cw;
                cr = ncr;
            }
        }
        if (t == 0) std::memcpy(wt_prev, wt_cur, sizeof(wt_prev));

        // 2. Extract 2-band noise energy & centroids -> Unconditionally stable RBJ Biquad Bandpass!
        const float* zn = zn_all + t * cn;
        float p1_sum = 1e-12f, f1_sum = 0.0f, p2_sum = 1e-12f, f2_sum = 0.0f;
        for (int b = 0; b < NB; b++) {
            float lm = eval_mel_dct(zn, cn, n_hz[b], inv_mel_max);
            float pw = fast_expf(2.0f * lm);
            if (n_hz[b] < 3800.0f) { p1_sum += pw; f1_sum += pw * n_hz[b]; }
            else                   { p2_sum += pw; f2_sum += pw * n_hz[b]; }
        }
        float fc1 = f1_sum / p1_sum; if (fc1 < 700.0f) fc1 = 700.0f; else if (fc1 > 3600.0f) fc1 = 3600.0f;
        float fc2 = f2_sum / p2_sum; if (fc2 < 4000.0f) fc2 = 4000.0f; else if (fc2 > 10000.0f) fc2 = 10000.0f;
        float g1 = std::sqrt(p1_sum / 6.0f) * 1.45f;
        float g2 = std::sqrt(p2_sum / 6.0f) * 1.45f;

        auto mk_bp = [&](float fc, float Q, float& b0, float& a1, float& a2) {
            float sw, cw; fast_sincosf(TWO_PI * fc / (float)SR, sw, cw);
            float al = sw / (2.0f * Q);
            float inv = 1.0f / (1.0f + al);
            b0 = al * inv;
            a1 = (-2.0f * cw) * inv;
            a2 = (1.0f - al) * inv;
        };
        float b0_1, a1_1, a2_1, b0_2, a1_2, a2_2;
        mk_bp(fc1, 1.25f, b0_1, a1_1, a2_1);
        mk_bp(fc2, 1.15f, b0_2, a1_2, a2_2);

        // 3. Render 256 samples: interpolated wavetable + Dual-Biquad LFSR noise!
        float df = (f_nxt - f_cur) / (float)HOP;
        float f = f_cur;
        for (int j = 0; j < HOP; j++) {
            ph += (double)f / (double)SR;
            ph -= std::floor(ph);
            float pos = (float)ph * (float)WT_N;
            int i0 = (int)pos & (WT_N - 1);
            int i1 = (i0 + 1) & (WT_N - 1);
            float fr = pos - (float)(int)pos;
            float v_prev = wt_prev[i0] + (wt_prev[i1] - wt_prev[i0]) * fr;
            float v_cur  = wt_cur[i0]  + (wt_cur[i1]  - wt_cur[i0])  * fr;
            float alpha = (float)j * (1.0f / (float)HOP);
            float voiced = v_prev + (v_cur - v_prev) * alpha;

            // 32-bit Galois LFSR white noise -> [-1, 1] (RMS = 1/sqrt(3) -> scale *1.732 for unit variance!)
            uint32_t lsb = lfsr & 1u;
            lfsr >>= 1;
            if (lsb) lfsr ^= 0xD0000001u;
            float wn = ((float)(int32_t)lfsr) * (1.73205f / 2147483648.0f);

            float y0_1 = b0_1 * (wn - x2_1) - a1_1 * y1_1 - a2_1 * y2_1;
            x2_1 = x1_1; x1_1 = wn; y2_1 = y1_1; y1_1 = y0_1;

            float y0_2 = b0_2 * (wn - x2_2) - a1_2 * y1_2 - a2_2 * y2_2;
            x2_2 = x1_2; x1_2 = wn; y2_2 = y1_2; y1_2 = y0_2;

            out[t * HOP + j] = voiced + y0_1 * g1 + y0_2 * g2;
            f += df;
        }
        std::memcpy(wt_prev, wt_cur, sizeof(wt_prev));
    }
    postprocess_level(out, end0, end1, pcm);
}
#else
// ---------------- Tier 1 (APU Direct): 32-sample x 4-bit Wave RAM + 15-bit LFSR Noise (Game Boy / Retro APU!) ----------------
static void vocode_zero_fft(const float* logf0, const float* zh_all, const float* zn_all,
                            int T, int ch, int cn, const float* phase, int n_phase,
                            int end0, int end1, Vec<float>& pcm) {
    static constexpr int WT_N = 32;
    static constexpr float TWO_PI = (float)(2.0 * PI);
    float inv_mel_max = (float)(1.0 / std::log1p(12000.0 / 700.0));
    int n_samp = T * HOP;
    Vec<float> out; out.resize(n_samp);

    // 8 retro noise frequency divider steps (1.2 kHz .. 11 kHz)
    static const float N_HZ[8] = {1200, 1800, 2600, 3600, 4800, 6400, 8200, 10500};

    // First pass: build DC-centered 32-sample x 4-bit Wave RAM & companded 4-bit hardware volume levels
    float max_v_amp = 1e-4f, max_n_amp = 1e-4f;
    Vec<float> frame_v_amp, frame_n_amp, frame_n_clk;
    Vec<uint8_t> wave_ram; // T * 32 4-bit samples (0..15)
    frame_v_amp.resize(T); frame_n_amp.resize(T); frame_n_clk.resize(T);
    wave_ram.resize(T * WT_N);

    for (int t = 0; t < T; t++) {
        float f_cur = 200.0f * fast_expf(logf0[t]);
        if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
        const float* zh = zh_all + t * ch;
        float h_nyq = 0.45f * (float)SR / f_cur; if (h_nyq < 1.0f) h_nyq = 1.0f;
        // Band-limit strictly below 32-sample Nyquist (< 12 harmonics & < 3.6 kHz) to prevent foldover distortion!
        int n_harm = (int)(3600.0f / f_cur); if (n_harm < 2) n_harm = 2; if (n_harm > 12) n_harm = 12;
        float norm_h = std::sqrt(2.0f / h_nyq);
        float wt[WT_N]; std::memset(wt, 0, sizeof(wt));
        for (int m = 1; m <= n_harm; m++) {
            float fh = f_cur * (float)m;
            float amp = fast_expf(eval_mel_dct(zh, ch, fh, inv_mel_max)) * norm_h;
            float gp = 0.0f;
            float bin_f = fh * ((float)N_FFT_H / (float)SR);
            for (int i = 0; i < n_phase && i < 6; i++) {
                float val = phase[i] / (1.0f + (float)(i + 1) * 0.25f);
                float sv, cv; fast_sincosf(TWO_PI * (float)(i + 1) * bin_f / (float)N_FFT_H, sv, cv);
                gp += 2.0f * val * sv;
            }
            float w_step = TWO_PI * (float)m / (float)WT_N;
            float sw, cw, s0, c0;
            fast_sincosf(w_step, sw, cw);
            fast_sincosf(gp + 0.16f * (float)(m * (m - 1)), s0, c0);
            float cr = c0, sr = s0;
            for (int i = 0; i < WT_N; i++) {
                wt[i] += amp * cr;
                float ncr = cr * cw - sr * sw; sr = cr * sw + sr * cw; cr = ncr;
            }
        }
        // Remove DC offset before 4-bit quantization
        float mean = 0.0f; for (int i = 0; i < WT_N; i++) mean += wt[i]; mean *= (1.0f / (float)WT_N);
        float pk = 1e-6f;
        for (int i = 0; i < WT_N; i++) { wt[i] -= mean; float a = std::fabs(wt[i]); if (a > pk) pk = a; }
        frame_v_amp[t] = pk;
        if (pk > max_v_amp) max_v_amp = pk;
        // Quantize to authentic 4-bit unsigned Wave RAM (0..15) with soft peak headroom
        uint8_t* wr = wave_ram.d + t * WT_N;
        for (int i = 0; i < WT_N; i++) {
            int q = (int)std::llround((wt[i] / pk) * 7.0f + 7.5f);
            if (q < 0) q = 0; else if (q > 15) q = 15;
            wr[i] = (uint8_t)q;
        }

        // CH4 LFSR Noise: balanced RMS (matches +-1 square LFSR crest factor!) + peak band clock rate
        const float* zn = zn_all + t * cn;
        float p_tot = 1e-12f, best_p = -1.0f, best_hz = 4800.0f;
        for (int b = 0; b < 8; b++) {
            float pw = fast_expf(2.0f * eval_mel_dct(zn, cn, N_HZ[b], inv_mel_max));
            p_tot += pw;
            if (pw > best_p) { best_p = pw; best_hz = N_HZ[b]; }
        }
        float na = std::sqrt(p_tot / 8.0f) * 0.28f;
        frame_n_amp[t] = na;
        frame_n_clk[t] = best_hz * 2.0f;
        if (na > max_n_amp) max_n_amp = na;
    }

    // Second pass: Hardware-accurate 2-channel APU synthesis + authentic DAC RC output filter
    double ph = 0.0, n_acc = 0.0;
    uint16_t lfsr15 = 0x7FFFu;
    float lfsr_out = 1.0f, prev_lfsr = 1.0f, hp_n = 0.0f;
    float gv_cur = 0.0f, gn_cur = 0.0f, dac_lp = 0.0f;
    // Companded 4-bit volume table (quadratic -> smooth quiet syllables without 1-bit crackling!)
    auto quant_vol4 = [](float amp, float max_amp) -> float {
        float norm = amp / (max_amp > 1e-6f ? max_amp : 1e-6f);
        if (norm <= 0.0f) return 0.0f;
        int q = (int)std::llround(std::sqrt(norm > 1.0f ? 1.0f : norm) * 15.0f);
        if (q < 0) q = 0; else if (q > 15) q = 15;
        float r = (float)q / 15.0f;
        return (r * r) * max_amp;
    };

    for (int t = 0; t < T; t++) {
        float f_cur = 200.0f * fast_expf(logf0[t]);
        if (f_cur < 50.0f) f_cur = 50.0f; else if (f_cur > 1100.0f) f_cur = 1100.0f;
        float f_nxt = 200.0f * fast_expf(logf0[t + 1 < T ? t + 1 : T - 1]);
        if (f_nxt < 50.0f) f_nxt = 50.0f; else if (f_nxt > 1100.0f) f_nxt = 1100.0f;
        float df = (f_nxt - f_cur) / (float)HOP;
        float f = f_cur;

        float gv_tgt = quant_vol4(frame_v_amp[t], max_v_amp);
        float gn_tgt = quant_vol4(frame_n_amp[t], max_n_amp);
        double n_step = (double)frame_n_clk[t] / (double)SR;
        const uint8_t* wr = wave_ram.d + t * WT_N;
        const uint8_t* wr_prev = (t > 0) ? (wave_ram.d + (t - 1) * WT_N) : wr;

        for (int j = 0; j < HOP; j++) {
            // Smooth 4-bit register envelope slew (eliminates frame-boundary clicks!)
            gv_cur += 0.04f * (gv_tgt - gv_cur);
            gn_cur += 0.04f * (gn_tgt - gn_cur);

            // CH3: 32-sample x 4-bit Wave RAM with 16-sample crossfade at frame edge
            ph += (double)f / (double)SR;
            ph -= std::floor(ph);
            int idx = ((int)(ph * (double)WT_N)) & (WT_N - 1);
            float w_now = ((float)wr[idx] - 7.5f) * (1.0f / 7.5f);
            if (j < 16) {
                float w_old = ((float)wr_prev[idx] - 7.5f) * (1.0f / 7.5f);
                float a = (float)j * (1.0f / 16.0f);
                w_now = w_old + (w_now - w_old) * a;
            }
            float ch3 = w_now * gv_cur;

            // CH4: 15-bit hardware LFSR + 1-pole coupling HPF (removes muddy DC/low-freq buzz)
            n_acc += n_step;
            while (n_acc >= 1.0) {
                n_acc -= 1.0;
                uint16_t x = (uint16_t)((lfsr15 ^ (lfsr15 >> 1)) & 1u);
                lfsr15 = (uint16_t)((lfsr15 >> 1) | (x << 14));
                lfsr_out = (lfsr15 & 1u) ? -1.0f : 1.0f;
            }
            hp_n = (lfsr_out - prev_lfsr) * 0.5f + 0.72f * hp_n;
            prev_lfsr = lfsr_out;

            // Authentic retro DAC RC low-pass output filter (~6.5 kHz) removes harsh staircase aliasing!
            float mix = ch3 + hp_n * gn_cur;
            dac_lp += 0.58f * (mix - dac_lp);
            out[t * HOP + j] = dac_lp;
            f += df;
        }
    }
    postprocess_level(out, end0, end1, pcm);
}
#endif
#endif

#ifndef AWA_WASM
static bool write_wav(const char* path, const float* pcm, int n) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    uint32_t dsz = (uint32_t)n * 2, rsz = 36 + dsz, sr = SR, br = SR * 2, fmt = 16;
    uint16_t pcm_t = 1, ch = 1, ba = 2, bps = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&rsz, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmt, 4, 1, f); std::fwrite(&pcm_t, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&sr, 4, 1, f); std::fwrite(&br, 4, 1, f); std::fwrite(&ba, 2, 1, f); std::fwrite(&bps, 2, 1, f);
    std::fwrite("data", 1, 4, f); std::fwrite(&dsz, 4, 1, f);
    Vec<int16_t> buf; buf.resize(n);
    for (int i = 0; i < n; i++) {
        float v = pcm[i]; if (v < -1.0f) v = -1.0f; else if (v > 1.0f) v = 1.0f;
        buf[i] = (int16_t)(v * 32767.0f);
    }
    std::fwrite(buf.d, 2, (size_t)n, f);
    std::fclose(f);
    return true;
}
#endif

static void apply_peaking_eq(float* pcm, int n, double f0, double Q, float gain_db) {
    // RBJ peaking EQ
    const double A = std::pow(10.0, (double)gain_db / 40.0);
    const double w0 = 2.0 * PI * f0 / (double)SR;
    const double cw = std::cos(w0), sw = std::sin(w0);
    const double alpha = sw / (2.0 * Q);
    const double nb0 = (1.0 + alpha * A) / (1.0 + alpha / A);
    const double nb1 = (-2.0 * cw) / (1.0 + alpha / A);
    const double nb2 = (1.0 - alpha * A) / (1.0 + alpha / A);
    const double na1 = (-2.0 * cw) / (1.0 + alpha / A);
    const double na2 = (1.0 - alpha / A) / (1.0 + alpha / A);
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
    for (int i = 0; i < n; i++) {
        double x = (double)pcm[i];
        double y = nb0 * x + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        if (y > 0.99) y = 0.99; else if (y < -0.99) y = -0.99;
        pcm[i] = (float)y;
    }
}

static bool synthesize_pcm(const Model& M, const char* text, Vec<float>& pcm) {
    Vec<int> ids, pit;
    if (!text_to_ids_pit(text, ids, pit)) return false;
    int L = ids.n, D = M.c.D, nl = M.c.el + M.c.dl;

    float art[VOCAB][N_ART], bd56[VOCAB];
    build_articulatory(art);
    expand_base_dur(M.base_dur, bd56);
    Vec<float> pros; pros.resize(L * N_PROS);
    compute_prosody_v2(ids.d, pit.d, L, pros.d);

    // gb_mat = gb_u (2*nl, gb_r) @ gb_v (gb_r, D)
    Vec<float> gb; gb.resize(2 * nl * D);
    for (int i = 0; i < 2 * nl; i++)
        for (int d = 0; d < D; d++) {
            float s = 0;
            for (int r = 0; r < M.c.gb_r; r++) s += M.gb_u[i * M.c.gb_r + r] * M.gb_v[r * D + d];
            gb[i * D + d] = s;
        }

    // Encoder input: rn([art[ids], pros] @ in_proj)
    Vec<float> h; h.resize(L * D);
    for (int i = 0; i < L; i++) {
        const float* ai = art[ids[i]];
        const float* pi = pros.d + i * N_PROS;
        for (int d = 0; d < D; d++) {
            float s = 0;
            for (int j = 0; j < N_ART; j++) s += ai[j] * M.in_proj[j * D + d];
            for (int j = 0; j < N_PROS; j++) s += pi[j] * M.in_proj[(N_ART + j) * D + d];
            h[i * D + d] = s;
        }
    }
    rms_norm(h.d, L, D);
    if (M.c.sep) run_stack(h.d, L, D, M.c.eh, M.c.ek, 0, M.c.el, nl, gb.d, M.edw.d, M.ew1.d, M.ew2.d);
    else         run_stack(h.d, L, D, M.c.dh, M.c.dk, 0, M.c.el, nl, gb.d, M.dw.d,  M.w1.d,  M.w2.d);

    // Durations
    Vec<int> dur, end; dur.resize(L); end.resize(L);
    int T = 0;
    for (int i = 0; i < L; i++) {
        float d0 = bd56[ids[i]] + M.durb[0], d1 = M.durb[1];
        for (int d = 0; d < D; d++) { d0 += h[i * D + d] * M.dur_w[d * 2]; d1 += h[i * D + d] * M.dur_w[d * 2 + 1]; }
        for (int j = 0; j < N_PROS; j++) { d0 += pros[i * N_PROS + j] * M.dur_lin[j * 2]; d1 += pros[i * N_PROS + j] * M.dur_lin[j * 2 + 1]; }
        bool on = (ids[i] == 1 || ids[i] == 2 || ids[i] == 4 || ids[i] >= 8 || d1 > 0.0f);
        float c0 = d0 < 0.0f ? 0.0f : (d0 > 6.0f ? 6.0f : d0);
        int di = on ? (int)std::rint(std::expm1(c0) * (double)g_style.speed) : 0;
        if (on && di < 1) di = 1;
        dur[i] = di; T += di; end[i] = T;
    }
    if (T <= 0) return false;

    // Expand to frame level + x_pos
    Vec<int> ix; ix.resize(T);
    Vec<float> hd, f0_macro, x_r0, x_r1;
    hd.resize(T * D); f0_macro.resize(T); x_r0.resize(T); x_r1.resize(T);
    int cur = 0;
    for (int i = 0; i < L; i++) {
        int di = dur[i];
        for (int off = 0; off < di; off++, cur++) {
            ix[cur] = i;
            float rel = ((float)off + 0.5f) / (float)di;
            float edge = (float)(off < di - 1 - off ? off : di - 1 - off);
            if (edge > 8.0f) edge = 8.0f;
            float xp[4] = { rel, 1.0f - rel, std::log1p((float)di) * 0.25f, edge * 0.125f };
            x_r0[cur] = rel; x_r1[cur] = 1.0f - rel;
            for (int d = 0; d < D; d++) {
                float s = h[i * D + d];
                for (int k = 0; k < 4; k++) s += xp[k] * M.pos[k * D + d];
                hd[cur * D + d] = s;
            }
        }
    }
    rms_norm(hd.d, T, D);
    if (M.c.sep) run_stack(hd.d, T, D, M.c.dh, M.c.dk, M.c.el, M.c.dl, nl, gb.d, M.ddw.d, M.dw1.d, M.dw2.d);
    else         run_stack(hd.d, T, D, M.c.dh, M.c.dk, M.c.el, M.c.dl, nl, gb.d, M.dw.d,  M.w1.d,  M.w2.d);

    // Dual-scale F0: Bezier macro + asymmetric exp smoothing + frame micro-prosody (hd @ f0_d)
    Vec<float> f0_q; f0_q.resize(L * 3);
    for (int i = 0; i < L; i++) {
        for (int k = 0; k < 3; k++) {
            float s = 0;
            for (int j = 0; j < N_PROS; j++) s += pros[i * N_PROS + j] * M.f0_lin[j * 3 + k];
            for (int d = 0; d < D; d++) s += h[i * D + d] * M.f0_h[d * 3 + k];
            f0_q[i * 3 + k] = s;
        }
    }
    for (int t = 0; t < T; t++) {
        const float* fq = f0_q.d + ix[t] * 3;
        float r0 = x_r0[t], r1 = x_r1[t];
        f0_macro[t] = r1 * r1 * fq[0] + 2.0f * r0 * r1 * fq[1] + r0 * r0 * fq[2];
    }
    auto softplus_clamp = [](float x) {
        float v = (x > 20.0f) ? x : std::log1p(std::exp(x));
        return v < 0.15f ? 0.15f : (v > 5.0f ? 5.0f : v);
    };
    float tf = softplus_clamp(M.f0_tau[0]), tb = softplus_clamp(M.f0_tau[1]);
    float kern[11], ksum = 0;
    for (int k = 0; k < 5; k++) { kern[k] = std::exp(-(float)(5 - k) / tf); ksum += kern[k]; }
    kern[5] = 1.0f; ksum += 1.0f;
    for (int k = 0; k < 5; k++) { kern[6 + k] = std::exp(-(float)(k + 1) / tb); ksum += kern[6 + k]; }
    for (int k = 0; k < 11; k++) kern[k] /= ksum;

    Vec<float> f0; f0.resize(T);
    for (int t = 0; t < T; t++) {
        float sm = 0;
        for (int k = 0; k < 11; k++) {
            int s = t + k - 5;
            if (s >= 0 && s < T) sm += f0_macro[s] * kern[k];
        }
        float fd = 0;
        for (int d = 0; d < D; d++) fd += hd[t * D + d] * M.f0_d[d];
        f0[t] = sm + fd + M.f0_bias;
    }
    if (g_style.pitch != 1.0f) {
        float add = (float)std::log((double)g_style.pitch);
        for (int t = 0; t < T; t++) {
            float hz = 200.0f * (float)std::exp((double)f0[t]);
            if (hz < 1100.0f) f0[t] += add;
        }
    }

    int ch = M.c.ch, cn = M.c.cn;
#if AWA_VOCODER_TIER == 3
    // Tier 3 (HQ): 0-byte Mel-DCT projection -> float32 log-magnitude spectra (spec_h: T x 257, spec_n: T x 129)
    Vec<float> spec_h, spec_n;
    spec_h.resize(T * N_BINS_H); spec_n.resize(T * N_BINS_N);
    double mel_max = std::log1p(12000.0 / 700.0);
    float zh[32], zn[16];
    {
        Vec<float> Bh, Bn;
        Bh.resize(ch * N_BINS_H); Bn.resize(cn * N_BINS_N);
        for (int b = 0; b < N_BINS_H; b++) {
            double th = (std::log1p((12000.0 * b / (N_BINS_H - 1)) / 700.0) / mel_max) * PI;
            for (int k = 0; k < ch; k++) Bh[k * N_BINS_H + b] = (float)std::cos((double)k * th);
        }
        for (int b = 0; b < N_BINS_N; b++) {
            double th = (std::log1p((12000.0 * b / (N_BINS_N - 1)) / 700.0) / mel_max) * PI;
            for (int k = 0; k < cn; k++) Bn[k * N_BINS_N + b] = (float)std::cos((double)k * th);
        }
        for (int t = 0; t < T; t++) {
            const float* hdt = hd.d + t * D;
            for (int k = 0; k < ch; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                zh[k] = s * sc + M.mcep_mean[k];
            }
            for (int k = 0; k < cn; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                zn[k] = s * sc + M.mcep_mean[ch + k];
            }
            float* sh = spec_h.d + (size_t)t * N_BINS_H;
            std::memset(sh, 0, sizeof(float) * N_BINS_H);
            for (int k = 0; k < ch; k++) {
                float z = zh[k]; const float* bk = Bh.d + k * N_BINS_H;
                for (int b = 0; b < N_BINS_H; b++) sh[b] += z * bk[b];
            }
            float* sn = spec_n.d + (size_t)t * N_BINS_N;
            std::memset(sn, 0, sizeof(float) * N_BINS_N);
            for (int k = 0; k < cn; k++) {
                float z = zn[k]; const float* bk = Bn.d + k * N_BINS_N;
                for (int b = 0; b < N_BINS_N; b++) sn[b] += z * bk[b];
            }
        }
    }
    if (g_style.formant != 1.0f) {
        float kf = g_style.formant;
        Vec<float> th, tn; th.resize(T * N_BINS_H); tn.resize(T * N_BINS_N);
        for (int t = 0; t < T; t++) {
            const float* sh = spec_h.d + t * N_BINS_H; float* dh = th.d + t * N_BINS_H;
            for (int b = 0; b < N_BINS_H; b++) {
                float x = (float)b / kf; int i0 = (int)x;
                if (i0 >= N_BINS_H - 1) { dh[b] = sh[N_BINS_H - 1]; }
                else { float a = x - (float)i0; dh[b] = sh[i0] * (1.0f - a) + sh[i0 + 1] * a; }
            }
            const float* sn = spec_n.d + t * N_BINS_N; float* dn = tn.d + t * N_BINS_N;
            for (int b = 0; b < N_BINS_N; b++) {
                float x = (float)b / kf; int i0 = (int)x;
                if (i0 >= N_BINS_N - 1) { dn[b] = sn[N_BINS_N - 1]; }
                else { float a = x - (float)i0; dn[b] = sn[i0] * (1.0f - a) + sn[i0 + 1] * a; }
            }
        }
        std::memcpy(spec_h.d, th.d, sizeof(float) * (size_t)T * N_BINS_H);
        std::memcpy(spec_n.d, tn.d, sizeof(float) * (size_t)T * N_BINS_N);
    }
    vocode_pcm(f0.d, spec_h.d, spec_n.d, T, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], pcm);
    if (g_style.presence_db != 0.0f) apply_peaking_eq(pcm.d, pcm.n, 2800.0, 1.0, g_style.presence_db);
    if (g_style.warm_db != 0.0f) apply_peaking_eq(pcm.d, pcm.n, 750.0, 1.0, g_style.warm_db);
    if (g_style.low_db != 0.0f) apply_peaking_eq(pcm.d, pcm.n, 300.0, 0.6, g_style.low_db);
    if (g_style.air_db != 0.0f) apply_peaking_eq(pcm.d, pcm.n, 9000.0, 0.7, g_style.air_db);
#else
    // Tier 1 (APU) & Tier 2 (MCU): ZERO FFT, ZERO 257-bin spectrum expansion! Pass compact (zh, zn) directly!
    Vec<float> zh_all, zn_all;
    zh_all.resize(T * ch); zn_all.resize(T * cn);
    for (int t = 0; t < T; t++) {
        const float* hdt = hd.d + t * D;
        int fid = ids[ix[t]];
        float* zh = zh_all.d + t * ch;
        float* zn = zn_all.d + t * cn;
        int fids[5];
        if (M.has_coart_prior) {
            for (int o = -2; o <= 2; o++) {
                int s = t + o; if (s < 0) s = 0; else if (s >= T) s = T - 1;
                fids[o + 2] = ids[ix[s]];
            }
        }
        for (int k = 0; k < ch; k++) {
            float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
            float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
            float pr = 0.0f;
            if (M.has_coart_prior) {
                for (int o = 0; o < 5; o++) pr += COART_K[o] * M.prior_h[fids[o] * ch + k];
                pr *= M.alpha_prior[0];
            } else if (M.has_prior) pr = M.alpha_prior[0] * M.prior_h[fid * ch + k];
            zh[k] = s * sc + M.mcep_mean[k] + pr;
        }
        for (int k = 0; k < cn; k++) {
            float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
            float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
            float pr = 0.0f;
            if (M.has_coart_prior) {
                for (int o = 0; o < 5; o++) pr += COART_K[o] * M.prior_n[fids[o] * cn + k];
                pr *= M.alpha_prior[1];
            } else if (M.has_prior) pr = M.alpha_prior[1] * M.prior_n[fid * cn + k];
            zn[k] = s * sc + M.mcep_mean[ch + k] + pr;
        }
    }
    vocode_zero_fft(f0.d, zh_all.d, zn_all.d, T, ch, cn, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], pcm);
#endif
    return true;
}

// Build-time Vocoder Quality Scaling (-DAWA_VOCODER_TIER=1|2|3, same 2KB / 754B models!):
//   -DAWA_VOCODER_TIER=3 (default): HQ 24 kHz Minimum-Phase Real-FFT STFT-OLA vocoder
//   -DAWA_VOCODER_TIER=2 (MCU)    : Zero-FFT 64-sample 16-bit Wavetable + Dual-SVF LFSR noise (~10x lighter vocoder!)
//   -DAWA_VOCODER_TIER=1 (APU)    : Zero-FFT Retro APU Direct (32-sample 4-bit Wave RAM + 15-bit LFSR noise!)
#ifndef AWA_VOCODER_TIER
#define AWA_VOCODER_TIER 3
#endif
#ifdef AWA_WASM
static Model g_wasm_model;
static float* g_wasm_pcm = nullptr;

extern "C" {
__attribute__((export_name("tts_load")))
int tts_load(const uint8_t* data, int len) {
    std::memset((void*)&g_wasm_model, 0, sizeof(Model));
    bool ok = g_wasm_model.load_mem(data, len);
    if (ok) wasm_mark();
    return ok ? 1 : 0;
}

__attribute__((export_name("tts_synth")))
int tts_synth(const char* text) {
    Vec<float> pcm;
    if (!synthesize_pcm(g_wasm_model, text, pcm)) { g_wasm_pcm = nullptr; return 0; }
    g_wasm_pcm = pcm.d;
    int n = pcm.n;
    pcm.d = nullptr; pcm.n = pcm.cap = 0;
    return n;
}

__attribute__((export_name("tts_pcm_ptr")))
const float* tts_pcm_ptr() { return g_wasm_pcm; }

__attribute__((export_name("tts_set_style")))
void tts_set_style(float pitch, float formant, float speed, float presence_db, float breath, float warm_db, float low_db, float air_db) {
    g_style.pitch = pitch > 0.0f ? pitch : 1.0f;
    g_style.formant = formant > 0.0f ? formant : 1.0f;
    g_style.speed = speed > 0.0f ? speed : 1.0f;
    g_style.presence_db = presence_db;
    g_style.breath = breath >= 0.0f ? breath : 0.3f;
    g_style.warm_db = warm_db;
    g_style.low_db = low_db;
    g_style.air_db = air_db;
}
} // extern "C"
#else
static bool synthesize(const Model& M, const char* text, const char* wav_path) {
    Vec<float> pcm;
    if (!synthesize_pcm(M, text, pcm)) return false;
    return write_wav(wav_path, pcm.d, pcm.n);
}

// Invoke Engine 2 (separate Kanji G2P binary) when input contains Kanji / numbers / ASCII
static bool run_g2p_engine(const char* g2p_bin, const char* g2p_model, const char* text, Vec<char>& out) {
    Vec<char> cmd;
    auto push_s = [&](const char* s) { while (*s) cmd.push(*s++); };
#if defined(_WIN32)
    push_s("\""); push_s(g2p_bin); push_s("\" \""); push_s(g2p_model); push_s("\" \"");
    for (const char* p = text; *p; p++) { if (*p == '"') push_s("\\\""); else cmd.push(*p); }
    push_s("\"");
#else
    push_s("'"); push_s(g2p_bin); push_s("' '"); push_s(g2p_model); push_s("' '");
    for (const char* p = text; *p; p++) { if (*p == '\'') push_s("'\\''"); else cmd.push(*p); }
    push_s("'");
#endif
    cmd.push('\0');
    FILE* pp = AWA_POPEN(cmd.d, "r");
    if (!pp) return false;
    char buf[512];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pp)) {
        for (size_t i = 0; i < n; i++) out.push(buf[i]);
    }
    int rc = AWA_PCLOSE(pp);
    while (out.n > 0 && (out[out.n - 1] == '\n' || out[out.n - 1] == '\r')) out.n--;
    out.push('\0');
    return rc == 0 && out.n > 1;
}

static void parse_style(const char* v) {
    // format: pitch,formant,speed,presence_db
    const char* p = v;
    float vals[8] = {1.0f, 1.0f, 1.0f, 0.0f, 0.3f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 8 && p && *p; i++) {
        char* end = nullptr;
        double x = std::strtod(p, &end);
        if (end == p) break;
        vals[i] = (float)x;
        p = (*end == ',') ? end + 1 : nullptr;
    }
    if (vals[0] > 0.0f) g_style.pitch = vals[0];
    if (vals[1] > 0.0f) g_style.formant = vals[1];
    if (vals[2] > 0.0f) g_style.speed = vals[2];
    g_style.presence_db = vals[3];
    g_style.breath = vals[4];
    g_style.warm_db = vals[5];
    g_style.low_db = vals[6];
    g_style.air_db = vals[7];
}

int main(int argc, char** argv) {
    const char* g2p_bin = nullptr;
    const char* g2p_model = nullptr;
    int a = 1;
    while (a < argc) {
        if (std::strcmp(argv[a], "--style") == 0 && a + 1 < argc) { parse_style(argv[a + 1]); a += 2; }
        else if (std::strcmp(argv[a], "--g2p") == 0 && a + 2 < argc) { g2p_bin = argv[a + 1]; g2p_model = argv[a + 2]; a += 3; }
        else break;
    }
    if (argc - a < 3) {
        std::fprintf(stderr, "Usage: %s [--g2p <g2p_bin> <g2p_model>] <model.k2fn> <text|-> <out.wav>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[a];
    const char* text_arg = argv[a + 1];
    const char* wav_path = argv[a + 2];

    Vec<char> text_buf;
    if (std::strcmp(text_arg, "-") == 0) {
        char b[512];
        while (size_t n = std::fread(b, 1, sizeof(b), stdin))
            for (size_t i = 0; i < n; i++) text_buf.push(b[i]);
        text_buf.push('\0');
    } else {
        for (const char* p = text_arg; *p; p++) text_buf.push(*p);
        text_buf.push('\0');
    }

    const char* reading = text_buf.d;
    Vec<char> g2p_out;
    if (g2p_bin && g2p_model && has_kanji_or_alnum(reading)) {
        if (!run_g2p_engine(g2p_bin, g2p_model, reading, g2p_out)) {
            std::fprintf(stderr, "G2P engine failed\n");
            return 2;
        }
        reading = g2p_out.d;
    }

    Model M;
    if (!M.load(model_path)) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path);
        return 3;
    }
    if (!synthesize(M, reading, wav_path)) {
        std::fprintf(stderr, "Synthesis failed for input\n");
        return 4;
    }
    return 0;
}
#endif
