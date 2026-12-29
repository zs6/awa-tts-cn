import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf

JS = os.path.abspath("tools/synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
OUT = "out/manbo_aligned"
os.makedirs(OUT, exist_ok=True)
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]
PARAMS = ["1.39", "1.00", "0.805", "-1.9", "0.53", "1.3", "2.0", "-2.3"]
for i, text in enumerate(TESTS):
    out = f"{OUT}/final_{i}.wav"
    r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(text), out] + PARAMS, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL", i, r.stderr[-200:]); continue
    h, dur = asr(out)
    c, _, _ = cer(text, h)
    w, sr = sf.read(out, dtype="float32")
    print(f"{i} CER={c:.3f} dur={len(w)/sr:.2f}s | {text} | {h}")
