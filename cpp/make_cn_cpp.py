#!/usr/bin/env python3
"""Generate awa_tts_cn.cpp (Chinese fork of src/awa_tts.cpp) from upstream source."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "awa-tts", "src", "awa_tts.cpp")
DST = os.path.join(HERE, "awa_tts_cn.cpp")
s = open(SRC, encoding="utf-8").read()


def rep(old, new, count=1):
    global s
    assert old in s, "missing: " + old[:80]
    s = s.replace(old, new, count)


def cut(start_marker, end_marker, new=""):
    """Replace text from start_marker (inclusive) to end_marker (exclusive)."""
    global s
    a = s.index(start_marker)
    b = s.index(end_marker, a)
    s = s[:a] + new + s[b:]


# 1. constants
rep("static constexpr int VOCAB = 56;", "static constexpr int VOCAB = 38;")
rep("static constexpr int N_BASE = 36;", "static constexpr int N_BASE = 38;")

# 2+3. Chinese frontend + Chinese articulatory / prosody
CN_FRONTEND = r'''// ---------------- Layout zh-l1-1 Phoneme Tables & Mandarin Pinyin Frontend ----------------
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

'''
cut("// ---------------- Layout ja-l1-1 Phoneme Tables & Japanese Hiragana/Katakana Frontend ----------------",
    "// ---------------- 0-Byte Analytic Japanese Physical Spectral Prior (A5V2 754B & A5HF 500B) ----------------",
    CN_FRONTEND)

# 4. remove Japanese analytic prior functions
cut("// ---------------- 0-Byte Analytic Japanese Physical Spectral Prior (A5V2 754B & A5HF 500B) ----------------",
    "struct ArchCfg {", "")

# 5. Model struct fields
rep("""struct Model {
    ArchCfg c;
    bool has_prior = false;
    bool has_coart_prior = false;
    float durb[2], f0_bias, f0_tau[2], alpha_prior[2], alpha_pros[2];
    float mcep_mean[40], glottal_phase[16], f0_lin[N_PROS * 3], dur_lin[N_PROS * 2];
    float base_dur[N_BASE];
    Vec<float> in_proj, dw, w1, w2, edw, ew1, ew2, ddw, dw1, dw2, gb_u, gb_v, pos, out_v, out_n, dur_w, f0_h, f0_d;
    Vec<float> prior_h, prior_n, prior_sh64, prior_sn32;
""", """struct Model {
    ArchCfg c;
    float durb[2], f0_bias, f0_tau[2];
    float mcep_mean[48], glottal_phase[16], f0_lin[N_PROS * 3], dur_lin[N_PROS * 2];
    float base_dur[N_BASE];
    Vec<float> in_proj, dw, w1, w2, edw, ew1, ew2, ddw, dw1, dw2, gb_u, gb_v, pos, out_v, out_n, dur_w, f0_h, f0_d;
""")

# 6+7. load_mem header + strip A5HF/A5/V2 branches
cut("""        const uint8_t* data = raw;
        has_prior = false; has_coart_prior = false;
        alpha_prior[0] = alpha_prior[1] = 0.0f;
        alpha_pros[0] = alpha_pros[1] = 0.0f;""",
    "        static const ArchCfg FN_CFG[3] = {",
    """        const uint8_t* data = raw;
        if (std::memcmp(data, "K2FN", 4) != 0) return false;
        int aid = data[4];
        if (aid < 0 || aid >= 6) return false;
""")
rep("""        static const ArchCfg FN_CFG[3] = {
            {false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 16}, // S1_20kb_dense_d24
            {true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 16}, // S2_20kb_sep_d22
            {false, 22, 42, 42, 4, 8, 7, 7, 5, 22, 12, 16}, // S3_15kb_dense_d22
        };
        static const ArchCfg V2_CFG[3] = {
            {false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 8},  // M1_20kb_dense_d24
            {false, 26, 60, 60, 4, 8, 7, 7, 7, 24, 12, 8},  // M2_20kb_shared_d26
            {true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 8},  // M3_20kb_sep_d22
        };
        c = is_fn ? FN_CFG[aid] : V2_CFG[aid];""",
    """        static const ArchCfg FN_CFG[6] = {
            {false, 24, 52, 52, 4, 8, 7, 7, 6, 24, 12, 16}, // 0: S1_20kb_dense_d24 (ja)
            {true,  22, 28, 48, 4, 8, 5, 7, 6, 24, 12, 16}, // 1: S2_20kb_sep_d22 (ja)
            {false, 22, 42, 42, 4, 8, 7, 7, 5, 22, 12, 16}, // 2: S3_15kb_dense_d22 (ja)
            {false, 48, 96, 96, 4, 8, 7, 7, 8, 24, 12, 16}, // 3: cn_probe (zh-l1-1)
            {true,  32, 48, 96, 4, 8, 5, 7, 8, 24, 12, 16}, // 4: cn_probe_s
            {false, 80, 160, 160, 6, 10, 7, 7, 12, 32, 16, 16}, // 5: cn_probe_l
        };
        c = FN_CFG[aid];""")

# 8a. remove coart f0 prior block in synthesize_pcm
rep("""        if (M.has_coart_prior) {
            const float* p = pros.d + i * N_PROS;
            float decl = -0.14f * p[4] - 0.12f * p[8] - 0.08f * p[9];
            float qr = 0.28f * p[10];
            float ap0 = M.alpha_pros[0];
            f0_q[i * 3 + 0] += ap0 * (decl - 0.08f * p[1] + 0.10f * p[2] + 0.16f * p[3]);
            f0_q[i * 3 + 1] += ap0 * (decl - 0.08f * p[1] + 0.12f * p[2] + 0.14f * p[3] + 0.4f * qr);
            f0_q[i * 3 + 2] += ap0 * (decl - 0.09f * p[1] + 0.10f * p[2] - 0.04f * p[3] + qr);
        }
""", "")
rep("    static const float COART_K[5] = {0.10f, 0.22f, 0.36f, 0.22f, 0.10f};\n", "")

# 8c. remove coart branch in spec computation: replace "if (M.has_coart_prior) { ... } else {" with "{"
a = s.index("    if (M.has_coart_prior) {\n        // A5HF (500 B): 5-tap coarticulated")
b = s.index("    } else {\n        Vec<float> Bh, Bn;", a)
s = s[:a] + "    {\n" + s[b + len("    } else {\n"):]

# 8d. has_prior additions
rep("""            int fid = ids[ix[t]];
            for (int k = 0; k < ch; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                zh[k] = s * sc + M.mcep_mean[k] + (M.has_prior ? M.alpha_prior[0] * M.prior_h[fid * ch + k] : 0.0f);
            }
            for (int k = 0; k < cn; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                zn[k] = s * sc + M.mcep_mean[ch + k] + (M.has_prior ? M.alpha_prior[1] * M.prior_n[fid * cn + k] : 0.0f);
            }""", """            for (int k = 0; k < ch; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_v[d * ch + k];
                float sc = (k == 0) ? 3.0f : (1.5f / (1.0f + 0.25f * (float)k));
                zh[k] = s * sc + M.mcep_mean[k];
            }
            for (int k = 0; k < cn; k++) {
                float s = 0; for (int d = 0; d < D; d++) s += hdt[d] * M.out_n[d * cn + k];
                float sc = (k == 0) ? 2.5f : (1.2f / (1.0f + 0.28f * (float)k));
                zn[k] = s * sc + M.mcep_mean[ch + k];
            }""")

# header comment
s = s.replace("// Awa-TTS Ultra-Tiny Cross-Platform Native Acoustic TTS Engine (Zero-STL C++20, ~50 KB!)",
              "// Awa-TTS-CN: Chinese fork of Awa-TTS Ultra-Tiny Native Acoustic TTS Engine (Zero-STL C++20)\n// Input: whitespace-separated pinyin tokens with tone digits (e.g. \"jin1 tian1 .\"), zh-l1-1 layout.")


# torch.round uses round-half-to-even; use std::rint (current rounding mode = nearest-even) for parity
rep("int di = on ? (int)std::llround(std::expm1(c0)) : 0;", "int di = on ? (int)std::rint(std::expm1(c0)) : 0;")


# ---------------- Breath / aperiodicity calibration inside vocoder ----------------
rep("""    int n_samp = T * HOP;
    Vec<float> f0_log, pulse, out, acc, wsum, pad;""", """    int n_samp = T * HOP;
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
    Vec<float> f0_log, pulse, out, acc, wsum, pad;""")

# ---------------- Voice style (pitch / formant / speed / presence EQ) ----------------
rep("static constexpr double PI = 3.14159265358979323846;", """static constexpr double PI = 3.14159265358979323846;

struct CnStyle { float pitch = 1.0f; float formant = 1.0f; float speed = 1.0f; float presence_db = 0.0f; float breath = 0.3f; float warm_db = 0.0f; float low_db = 0.0f; float air_db = 0.0f; };
static CnStyle g_style;""")

rep("static bool synthesize_pcm(const Model& M, const char* text, Vec<float>& pcm) {", """static void apply_peaking_eq(float* pcm, int n, double f0, double Q, float gain_db) {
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

static bool synthesize_pcm(const Model& M, const char* text, Vec<float>& pcm) {""")

rep("int di = on ? (int)std::rint(std::expm1(c0)) : 0;",
    "int di = on ? (int)std::rint(std::expm1(c0) * (double)g_style.speed) : 0;")

rep("""        f0[t] = sm + fd + M.f0_bias;
    }

    int ch = M.c.ch, cn = M.c.cn;""", """        f0[t] = sm + fd + M.f0_bias;
    }
    if (g_style.pitch != 1.0f) {
        float add = (float)std::log((double)g_style.pitch);
        for (int t = 0; t < T; t++) {
            float hz = 200.0f * (float)std::exp((double)f0[t]);
            if (hz < 1100.0f) f0[t] += add;
        }
    }

    int ch = M.c.ch, cn = M.c.cn;""")

rep("    vocode_pcm(f0.d, spec_h.d, spec_n.d, T, M.glottal_phase, M.c.n_phase, dur[0], dur[L - 1], pcm);", """    if (g_style.formant != 1.0f) {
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
    if (g_style.air_db != 0.0f) apply_peaking_eq(pcm.d, pcm.n, 9000.0, 0.7, g_style.air_db);""")

rep("""__attribute__((export_name("tts_pcm_ptr")))
const float* tts_pcm_ptr() { return g_wasm_pcm; }
} // extern "C\"""", """__attribute__((export_name("tts_pcm_ptr")))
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
} // extern "C\"""")

rep("""int main(int argc, char** argv) {
    const char* g2p_bin = nullptr;
    const char* g2p_model = nullptr;
    int a = 1;
    if (argc >= 6 && std::strcmp(argv[1], "--g2p") == 0) {
        g2p_bin = argv[2];
        g2p_model = argv[3];
        a = 4;
    }""", """static void parse_style(const char* v) {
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
    }""")

open(DST, "w", encoding="utf-8").write(s)
print("wrote", DST, len(s), "bytes")
# sanity: no leftover Japanese-only identifiers in retained code
for bad in ["has_prior", "has_coart_prior", "alpha_prior", "alpha_pros", "prior_h", "prior_n", "prior_sh64", "prior_sn32", "COART_K", "is_fn", "is_v2", "is_a5", "is_hf", "ID_KY", "ID_CL", "ID_UA", "kana_one", "moras_of"]:
    hits = [i + 1 for i, ln in enumerate(s.splitlines()) if bad in ln]
    if hits:
        print("  leftover", bad, "at lines", hits[:8])
