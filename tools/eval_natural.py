import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")
JS = os.path.abspath("tools/synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
os.makedirs("out/natural_demo", exist_ok=True)
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]
STYLES = [("orig", "1", "1", "1", "0", "0.3"),
          ("manbo", "1.16", "1.10", "0.94", "2.5", "0.3"),
          ("sweet", "1.28", "1.18", "0.90", "3.5", "0.3")]


def ap_profile(path):
    w, sr = sf.read(path, dtype="float32")
    w = w.astype(np.float64)
    f0, t = pw.harvest(w, sr, f0_floor=60, f0_ceil=600, frame_period=1000 * 256 / sr)
    ap = pw.d4c(w, f0, t, sr)
    v = f0 > 0
    a = ap[v]
    nb = a.shape[1]
    return np.array([a[:, : max(1, nb // 12)].mean(), a[:, nb // 12: nb // 3].mean(), a[:, nb // 3:].mean()]), f0[f0 > 0]


for tag, p, f, s, e, b in STYLES:
    aps, cers, f0meds, durs = [], [], [], []
    for i, text in enumerate(TESTS):
        out = f"out/natural_demo/{tag}_{i}.wav"
        r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(text), out, p, f, s, e, b], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL", tag, i, r.stderr[-200:]); continue
        ap, v = ap_profile(out)
        aps.append(ap); f0meds.append(np.median(v))
        h, dur = asr(out)
        c, _, _ = cer(text, h)
        cers.append(c); durs.append(dur)
    print(f"{tag:6s} AP={np.round(np.mean(aps,0),3)} (real [0.131 0.305 0.667]) F0med={np.median(f0meds):.0f} dur_mean={np.mean(durs):.2f} CER={[round(c,2) for c in cers]} mean={np.mean(cers):.3f}")
