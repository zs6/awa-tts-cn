import os, subprocess, sys
sys.path.insert(0, ".")
from make_tokens import text_to_tokens
import numpy as np, soundfile as sf, pyworld as pw

SR = 24000
HOP = 1000 * 256 / SR
JS = os.path.abspath("tools/synth_style.js")
WASM = "cpp/awa_tts_cn.wasm"
MODEL = "out/final_models/awa-voice-cn-6kb.k2fn"
OUT = "out/manbo_aligned"
os.makedirs(OUT, exist_ok=True)
TESTS = ["今天天气不错，我们一起去公园散步吧。", "银行的行长说，2024年12月31号下午三点开会，不要迟到。",
         "你好，世界！", "请问，去火车站怎么走？", "北京大学的学生在图书馆里看书。", "绿色的小鸟在雪地里唱歌。"]
CANDIDATES = {
    "L": ("1.40", "1.00", "0.805", "-2.0", "0.53", "1.5", "2.5", "-2.5"),
    "M": ("1.40", "1.00", "0.805", "-1.9", "0.53", "1.3", "2.0", "-2.3"),
}


def load(p):
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    return w, sr


def env_stats(path):
    w, sr = load(path)
    w64 = w.astype(np.float64)
    f0, t = pw.harvest(w64, sr, f0_floor=70, f0_ceil=900, frame_period=HOP)
    sp = pw.cheaptrick(w64, f0, t, sr)
    ap = pw.d4c(w64, f0, t, sr)
    v = f0 > 0
    a = ap[v]
    nb = a.shape[1]
    prof = np.array([a[:, : max(1, nb // 12)].mean(), a[:, nb // 12: nb // 3].mean(), a[:, nb // 3:].mean()])
    env = 10 * np.log10(sp[v] + 1e-12).mean(0)
    f = f0[f0 > 0]
    return dict(dur=len(w) / sr, f0=np.median(f), p10=np.percentile(f, 10), p90=np.percentile(f, 90), ap=prof, env=env)


refs = [env_stats(f"out/manbo_ref/ref_{i}.wav") for i in range(6)]
freqs = np.linspace(0, SR / 2, len(refs[0]["env"]))
band_list = [(100, 400), (400, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6500), (6500, 8000), (8000, 10000)]
ref_env = np.mean([r["env"] for r in refs], 0)


def report(tag, stats):
    durs = np.array([s["dur"] for s in stats])
    rdur = np.array([r["dur"] for r in refs])
    env = np.mean([s["env"] for s in stats], 0)
    diff = env - ref_env
    # remove global offset
    m = (freqs >= 200) & (freqs <= 9000)
    off = diff[m].mean()
    diff0 = diff - off
    bands = " ".join(f"{lo}-{hi}:{diff0[(freqs>=lo)&(freqs<hi)].mean():+.1f}" for lo, hi in band_list)
    print(f"{tag:6s} dur={durs.mean():.2f}s (ref {rdur.mean():.2f}, ratio {durs.mean()/rdur.mean():.2f}) F0med={np.median([s['f0'] for s in stats]):.0f} p10={np.mean([s['p10'] for s in stats]):.0f} p90={np.mean([s['p90'] for s in stats]):.0f} AP={np.round(np.mean([s['ap'] for s in stats],0),3)} envRMS={np.sqrt((diff0[m]**2).mean()):.2f}dB")
    print("        EQdiff(ours-ref):", bands)


print("REF   manbo  dur=%.2fs F0med=%.0f p10=%.0f p90=%.0f AP=%s" % (
    np.mean([r["dur"] for r in refs]), np.median([r["f0"] for r in refs]),
    np.mean([r["p10"] for r in refs]), np.mean([r["p90"] for r in refs]), np.round(np.mean([r["ap"] for r in refs], 0), 3)))
report("base", [env_stats(f"out/natural_demo/orig_{i}.wav") for i in range(6)])

for tag, params in CANDIDATES.items():
    stats = []
    for i, text in enumerate(TESTS):
        out = f"{OUT}/{tag}_{i}.wav"
        r = subprocess.run(["node", JS, WASM, MODEL, text_to_tokens(text), out] + list(params), capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL", tag, i, r.stderr[-150:]); continue
        stats.append(env_stats(out))
    report(tag, stats)
