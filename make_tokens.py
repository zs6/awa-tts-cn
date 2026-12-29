#!/usr/bin/env python3
"""Chinese text -> pinyin token string for the C++ engine (awa-tts-cn).

Example: "今天天气不错。" -> "jin1 tian1 tian1 qi4 bu4 cuo4 ,"
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cn_frontend as fe


def text_to_tokens(text: str) -> str:
    out = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[，,、；;：:。.…—]+|[？?]+|[！!]+|\S", fe.normalize_text(text)):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            for base, tone in fe.apply_tone_sandhi(fe.g2p_syllables(part)):
                out.append(f"{base}{tone}")
        elif part[0] in fe.PUNCT_Q:
            out.append("?")
        elif part[0] in fe.PUNCT_EX:
            out.append("!")
        elif part in fe.SPACE:
            out.append("|")
        elif part[0] in fe.PUNCT_PAUSE:
            out.append(",")
        else:
            out.append(",")
    return " ".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: make_tokens.py <chinese text>")
        sys.exit(1)
    print(text_to_tokens(" ".join(sys.argv[1:])))
