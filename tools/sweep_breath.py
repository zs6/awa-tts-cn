import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")
EXE = os.path.join(T, "awa-tts-cn.exe")
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
os.makedirs("out/breath_demo", exist_ok=True)
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]


def ap_profile(path):
    w, sr = sf.read(path, dtype="float32")
    w = w.astype(np.float64)
    f0, t = pw.harvest(w, sr, f0_floor=60, f0_ceil=600, frame_period=1000 * 256 / sr)
    ap = pw.d4c(w, f0, t, sr)
    v = f0 > 0
    a = ap[v]
    nb = a.shape[1]
    return np.array([a[:, : max(1, nb // 12)].mean(), a[:, nb // 12: nb // 3].mean(), a[:, nb // 3:].mean()])


for b in [1.3, 1.4, 1.5]:
    aps, cers, durs = [], [], []
    for i, text in enumerate(TESTS):
        out = f"out/breath_demo/b{b:.1f}_{i}.wav"
        cmd = [EXE, "--style", f"1,1,1,0,{b}", MODEL, text_to_tokens(text), out]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
        if r.returncode != 0:
            print("FAIL", b, i, r.stderr[-150:]); continue
        aps.append(ap_profile(out))
        h, dur = asr(out)
        c, _, _ = cer(text, h)
        cers.append(c); durs.append(dur)
    ap = np.mean(aps, 0)
    print(f"breath={b:.1f} AP={np.round(ap,3)} (real [0.131 0.305 0.667]) | meanCER={np.mean(cers):.3f} cers={[round(c,2) for c in cers]} durs={np.round(durs,2).tolist()}")
