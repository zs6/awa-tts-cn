#!/usr/bin/env python3
"""Chinese (Mandarin) frontend for awa-tts: text -> (phone ids, tone ids).

Layout "zh-l1-1": 38 symbols = 8 control + 21 initials + 8 vowels + 1 coda.
Tone is carried in `pit`: 1=阴平 2=阳平 3=上声 4=去声 5=轻声 (0 = non-syllabic).
Orthographic y/w are folded into the finals (yi->i, ya->ia, wu->u, wa->ua, yu->v ...).
"""
from __future__ import annotations

import re
from typing import List, Tuple

SYMBOLS = (
    "<pad> <bos> <eos> <sp> <unk> _ ? ! "
    "b p m f d t n l g k h j q x zh ch sh r z c s "
    "a o e i u v ii iii "
    "ng"
).split(" ")
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
VOCAB = len(SYMBOLS)  # 38

ID_PAD, ID_BOS, ID_EOS, ID_SP, ID_UNK, ID_PAU, ID_Q, ID_EX = range(8)
INITIALS = SYMBOLS[8:29]  # 21
VOWELS = SYMBOLS[29:37]   # a o e i u v ii iii
ID_NG = SYM2ID["ng"]

# final spelling -> (phone list, nucleus offset)
FINALS = {
    "a": ("a", 0), "o": ("o", 0), "e": ("e", 0), "i": ("i", 0), "u": ("u", 0), "v": ("v", 0),
    "ai": ("a i", 0), "ei": ("e i", 0), "ao": ("a o", 0), "ou": ("o u", 0),
    "an": ("a n", 0), "en": ("e n", 0), "ang": ("a ng", 0), "eng": ("e ng", 0), "ong": ("o ng", 0),
    "ia": ("i a", 1), "ie": ("i e", 1), "iao": ("i a o", 1), "iu": ("i o u", 1),
    "ian": ("i e n", 1), "in": ("i n", 0), "iang": ("i a ng", 1), "ing": ("i ng", 0), "iong": ("i o ng", 1),
    "ua": ("u a", 1), "uo": ("u o", 1), "uai": ("u a i", 1), "ui": ("u e i", 1),
    "uan": ("u a n", 1), "un": ("u e n", 1), "uang": ("u a ng", 1), "ueng": ("u e ng", 1),
    "ve": ("v e", 1), "van": ("v e n", 1), "vn": ("v n", 0),
    "er": ("e r", 0),
}
ZERO_INITIAL_FINALS = {"a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er"}
# orthographic y-/w- syllables -> underlying final spelling
Y_MAP = {
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iu", "yan": "ian", "yin": "in",
    "yang": "iang", "ying": "ing", "yong": "iong", "yo": "o",
    "yu": "v", "yue": "ve", "yuan": "van", "yun": "vn",
}
W_MAP = {
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "ui", "wan": "uan",
    "wen": "un", "wang": "uang", "weng": "ueng",
}

PUNCT_PAUSE = set("，,、；;：:。.…—")
PUNCT_Q = set("？?")
PUNCT_EX = set("！!")
SPACE = set(" \t\u3000")


def _num_to_cn(n: int) -> str:
    digits = "零一二三四五六七八九"
    if n == 0:
        return "零"
    units = ["", "十", "百", "千", "万", "亿"]
    s = str(n)
    out, zero_pending = [], False
    L = len(s)
    for i, ch in enumerate(s):
        d = int(ch)
        pos = L - 1 - i
        if d == 0:
            zero_pending = True
            continue
        if zero_pending and out:
            out.append("零")
        zero_pending = False
        if pos >= 5:
            out.append(digits[d] + units[pos - 4] if False else digits[d])
            continue
        out.append(digits[d] + units[pos])
    txt = "".join(out)
    txt = re.sub(r"^一十", "十", txt)
    return txt


def normalize_text(text: str) -> str:
    """Expand Arabic numerals into spoken Chinese (years read digit by digit)."""
    text = re.sub(r"(\d{4})(?=年)", lambda m: "".join("零一二三四五六七八九"[int(c)] for c in m.group(1)) + "年", text)
    text = re.sub(r"(\d+(?:\.\d+)?)%", lambda m: "百分之" + _num_to_cn(int(float(m.group(1)))), text)

    def num(m):
        s = m.group(0)
        if "." in s:
            a, b = s.split(".")
            return _num_to_cn(int(a)) + "点" + "".join("零一二三四五六七八九"[int(c)] for c in b)
        return _num_to_cn(int(s))

    return re.sub(r"\d+(?:\.\d+)?", num, text)


def decompose(base: str) -> Tuple[str, str]:
    """Tone-stripped pinyin syllable -> (initial, final spelling)."""
    if base in Y_MAP:
        return "", Y_MAP[base]
    if base in W_MAP:
        return "", W_MAP[base]
    if base in ZERO_INITIAL_FINALS:
        return "", base
    ini = ""
    for cand in sorted(INITIALS, key=len, reverse=True):
        if base.startswith(cand):
            ini = cand
            break
    fin = base[len(ini):]
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    return ini, fin


def syllable_to_phones(base: str) -> Tuple[List[str], int]:
    ini, fin = decompose(base)
    if fin not in FINALS:
        raise KeyError(f"unknown final {fin!r} (initial {ini!r}) in syllable {base!r}")
    phones, nuc = FINALS[fin]
    plist = phones.split(" ")
    if plist == ["i"] and ini in ("z", "c", "s"):
        plist = ["iii"]
    elif plist == ["i"] and ini in ("zh", "ch", "sh", "r"):
        plist = ["ii"]
    if ini:
        plist = [ini] + plist
        nuc += 1
    return plist, nuc


def g2p_syllables(text: str) -> List[Tuple[str, int]]:
    """Text -> list of (tone-stripped pinyin base, tone 1..5)."""
    from pypinyin import Style, lazy_pinyin

    text = normalize_text(text)
    out: List[Tuple[str, int]] = []
    for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
        for syl in lazy_pinyin(chunk, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=False):
            m = re.match(r"^([a-z]+)([1-5])$", syl)
            if not m:
                continue
            out.append((m.group(1), int(m.group(2))))
    return out


def apply_tone_sandhi(syls: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """Basic Mandarin tone sandhi: 一/不 + 3+3."""
    s = [[p, t] for p, t in syls]
    n = len(s)
    for i in range(n):
        p, t = s[i]
        nxt = s[i + 1][1] if i + 1 < n else None
        if p == "yi" and t == 1 and nxt is not None:
            s[i][1] = 4 if nxt in (1, 2, 3) else (2 if nxt == 4 else 1)
        if p == "bu" and t == 4 and nxt == 4:
            s[i][1] = 2
    i = 0
    while i + 1 < n:
        if s[i][1] == 3 and s[i + 1][1] == 3:
            s[i][1] = 2
            i += 2
        else:
            i += 1
    return [(p, t) for p, t in s]


def syllables_to_ids(syls: List[Tuple[str, int]]) -> Tuple[List[int], List[int], List[float]]:
    ids: List[int] = []
    pit: List[int] = []
    nuc: List[float] = []
    for base, tone in syls:
        plist, nuc_off = syllable_to_phones(base)
        for k, ph in enumerate(plist):
            if ph not in SYM2ID:
                raise KeyError(f"phone {ph!r} from {base!r} not in table")
            ids.append(SYM2ID[ph])
            pit.append(tone)
            nuc.append(1.0 if k == nuc_off else 0.0)
    return ids, pit, nuc


def text_to_ids(text: str) -> Tuple[List[int], List[int]]:
    """Full frontend: raw text -> (ids with <bos>/<eos>/pauses, pit)."""
    ids: List[int] = [ID_BOS]
    pit: List[int] = [0]
    for part in re.findall(r"[\u4e00-\u9fff]+|[，,、；;：:。.…—]+|[？?]+|[！!]+|\S", normalize_text(text)):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            i2, p2, _ = syllables_to_ids(apply_tone_sandhi(g2p_syllables(part)))
            ids += i2
            pit += p2
        elif part[0] in PUNCT_Q:
            ids.append(ID_Q); pit.append(0)
        elif part[0] in PUNCT_EX:
            ids.append(ID_EX); pit.append(0)
        elif part in SPACE:
            ids.append(ID_SP); pit.append(0)
        elif part[0] in PUNCT_PAUSE:
            ids.append(ID_PAU); pit.append(0)
        else:
            ids.append(ID_UNK); pit.append(0)
    if ids[-1] != ID_EOS:
        ids.append(ID_EOS)
        pit.append(0)
    return ids, pit


if __name__ == "__main__":
    tests = [
        "今天天气不错，我们一起去公园散步吧。",
        "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
        "你好，世界！",
        "一共有35个人，对吧？",
        "绿色的小鸟在雪地里唱歌。",
    ]
    for t in tests:
        ids, pit = text_to_ids(t)
        print(t)
        print("  ", " ".join(f"{SYMBOLS[i]}/{p}" for i, p in zip(ids, pit) if i >= 5))
