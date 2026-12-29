import os, glob, numpy as np, soundfile as sf, pyworld as pw
from scipy.signal import resample_poly


def stats(w, sr, tag):
    f0, t = pw.harvest(w.astype(np.float64), sr, f0_floor=60, f0_ceil=600, frame_period=1000 * 256 / sr)
    v = f0[f0 > 0]
    T = len(w) // 256
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)
    xp = np.pad(w, (256, 512), mode="reflect")
    idx = np.arange(T)[:, None] * 256 + np.arange(512)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * win[None, :], axis=1))
    L = np.log(mag + 1e-6)
    mel = np.log1p(np.linspace(0, 12000, 257) / 700.0)
    pos = np.log1p(np.linspace(0, 12000, 64) / 700.0) / mel[-1] * 256
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, 256)
    a = pos - i0
    lm = (1 - a) * L[:, i0] + a * L[:, i1]
    return dict(tag=tag, f0med=float(np.median(v)), f0p10=float(np.percentile(v, 10)),
                f0p90=float(np.percentile(v, 90)), f0sd=float(np.std(v)), ltasp=lm.mean(0),
                voiced=float((f0 > 0).mean()))


wavs = glob.glob("data/BZNSYP/**/*.wav", recursive=True)
print("real wavs found:", len(wavs))
real = []
for p in wavs[:: max(1, len(wavs) // 30)][:30]:
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    if sr != 24000:
        w = resample_poly(w, 24000, sr).astype(np.float32)
    real.append(stats(w, 24000, "real"))
rl = np.mean([r["ltasp"] for r in real], 0)
print("REAL: f0med %.0f p10 %.0f p90 %.0f sd %.0f voiced %.2f" % (
    np.median([r["f0med"] for r in real]), np.mean([r["f0p10"] for r in real]),
    np.mean([r["f0p90"] for r in real]), np.mean([r["f0sd"] for r in real]), np.mean([r["voiced"] for r in real])))
np.save(os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build\ltas_real.npy"), rl)

for tag, paths in [("orig6k", [f"out/wasm_demo/wasm_{i}.wav" for i in range(6)]),
                   ("manbo", [f"out/style_demo/wasm_manbo_s{i}.wav" for i in range(1, 6)])]:
    gen = [stats(sf.read(p, dtype="float32")[0], 24000, tag) for p in paths if os.path.exists(p)]
    gl = np.mean([g["ltasp"] for g in gen], 0)
    np.save(os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build\ltas_" + tag + ".npy"), gl)
    print(f"{tag}: f0med {np.median([g['f0med'] for g in gen]):.0f} p10 {np.mean([g['f0p10'] for g in gen]):.0f} p90 {np.mean([g['f0p90'] for g in gen]):.0f} sd {np.mean([g['f0sd'] for g in gen]):.0f} voiced {np.mean([g['voiced'] for g in gen]):.2f}")
    d = gl - rl
    bands = [(0, 2), (2, 8), (8, 16), (16, 28), (28, 40), (40, 52), (52, 64)]
    print("  LTAS(gen-real) dB per band:", " ".join(f"{lo}-{hi}:{d[lo:hi].mean():+.1f}" for lo, hi in bands))
