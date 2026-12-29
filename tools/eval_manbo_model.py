import os, subprocess, sys
sys.path.insert(0, ".")
from eval_final import asr, cer
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

SR = 24000
HOP = 1000 * 256 / SR
JS = os.path.abspath("tools/synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "out/manbo_colab/awa-voice-cn-manbo-6kb.k2fn"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out/manbo_new"
os.makedirs(OUT, exist_ok=True)
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]
PARAMS = ["1", "1", "1", "0", "0.4", "0", "0", "0"]


def stats(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    w64 = w.astype(np.float64)
    f0, t = pw.harvest(w64, sr, f0_floor=70, f0_ceil=900, frame_period=HOP)
    sp = pw.cheaptrick(w64, f0, t, sr)
    ap = pw.d4c(w64, f0, t, sr)
    v = f0 > 0
    a = ap[v]; nb = a.shape[1]
    prof = np.array([a[:, :max(1, nb // 12)].mean(), a[:, nb // 12:nb // 3].mean(), a[:, nb // 3:].mean()])
    env = 10 * np.log10(sp[v] + 1e-12).mean(0)
    f = f0[f0 > 0]
    return dict(dur=len(w) / sr, f0=np.median(f), p10=np.percentile(f, 10), p90=np.percentile(f, 90), ap=prof, env=env)


refs = [stats(f"out/manbo_ref/ref_{i}.wav") for i in range(6)]
gens, cers = [], []
for i, text in enumerate(TESTS):
    out = f"{OUT}/new_{i}.wav"
    r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(text), out] + PARAMS, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL", i, r.stderr[-200:]); continue
    gens.append(stats(out))
    h, dur = asr(out); c, _, _ = cer(text, h); cers.append(c)
    print(f"  s{i} CER={c:.3f} dur={dur:.2f}s | {h}")

freqs = np.linspace(0, SR / 2, len(refs[0]["env"]))
ref_env = np.mean([r["env"] for r in refs], 0)
gen_env = np.mean([g["env"] for g in gens], 0)
diff = gen_env - ref_env
m = (freqs >= 200) & (freqs <= 9000)
off = diff[m].mean(); d0 = diff - off
bands = [(100, 400), (400, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6500), (6500, 8000), (8000, 10000)]
print("REF   dur=%.2fs F0med=%.0f p10=%.0f p90=%.0f AP=%s" % (
    np.mean([r["dur"] for r in refs]), np.median([r["f0"] for r in refs]), np.mean([r["p10"] for r in refs]),
    np.mean([r["p90"] for r in refs]), np.round(np.mean([r["ap"] for r in refs], 0), 3)))
print("NEW   dur=%.2fs F0med=%.0f p10=%.0f p90=%.0f AP=%s envRMS=%.2fdB meanCER=%.3f" % (
    np.mean([g["dur"] for g in gens]), np.median([g["f0"] for g in gens]), np.mean([g["p10"] for g in gens]),
    np.mean([g["p90"] for g in gens]), np.round(np.mean([g["ap"] for g in gens], 0), 3),
    np.sqrt((d0[m] ** 2).mean()), np.mean(cers)))
print("EQdiff(ours-ref):", " ".join(f"{lo}-{hi}:{d0[(freqs>=lo)&(freqs<hi)].mean():+.1f}" for lo, hi in bands))
