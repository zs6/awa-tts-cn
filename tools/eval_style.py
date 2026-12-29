import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")
EXE = os.path.join(T, "awa-tts-cn.exe")
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
os.makedirs("out/style_demo", exist_ok=True)

STYLES = [
    ("orig", ""),
    ("mild", "--style 1.15,1.10,0.95,3"),
    ("manbo", "--style 1.30,1.22,0.90,5"),
    ("hyper", "--style 1.45,1.35,0.84,6"),
]
text = "今天天气不错，我们一起去公园散步吧。"
tok = text_to_tokens(text)
for name, opt in STYLES:
    out = f"out/style_demo/s1_{name}.wav"
    cmd = [EXE] + (opt.split() if opt else []) + [MODEL, tok, out]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        print(name, "FAIL", r.stderr[-200:]); continue
    w, sr = sf.read(out, dtype="float32")
    f0, t = pw.harvest(w.astype(np.float64), sr, f0_floor=60, f0_ceil=800, frame_period=1000 * 256 / 24000)
    v = f0[f0 > 0]
    h, dur = asr(out); c, _, _ = cer(text, h)
    # spectral centroid
    X = np.abs(np.fft.rfft(w)); fr = np.fft.rfftfreq(len(w), 1 / sr)
    cent = (X * fr).sum() / X.sum()
    print(f"{name:6s} dur={len(w)/sr:.2f}s F0med={np.median(v):.0f}Hz F0p10={np.percentile(v,10):.0f} F0p90={np.percentile(v,90):.0f} centroid={cent:.0f}Hz CER={c:.3f} | {h}")
