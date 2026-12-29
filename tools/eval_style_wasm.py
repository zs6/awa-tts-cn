import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")
JS = os.path.join(T, "synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
os.makedirs("out/style_demo", exist_ok=True)
tests = [
    ("s1", "今天天气不错，我们一起去公园散步吧。"),
    ("s2", "银行的行长说，2024年12月31号下午三点开会，不要迟到。"),
    ("s3", "请问，去火车站怎么走？"),
    ("s4", "北京大学的学生在图书馆里看书。"),
    ("s5", "绿色的小鸟在雪地里唱歌。"),
    ("s6", "你好，世界！"),
]
for name, text in tests:
    out = f"out/style_demo/wasm_manbo_{name}.wav"
    r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(text), out, "1.30", "1.22", "0.90", "5"], capture_output=True, text=True)
    if r.returncode != 0:
        print(name, "FAIL", r.stderr[-200:]); continue
    h, dur = asr(out); c, _, _ = cer(text, h)
    print(f"{name} CER={c:.3f} dur={dur:.2f}s | {text} | {h}")
