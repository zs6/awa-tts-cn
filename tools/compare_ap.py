import os, glob, numpy as np, soundfile as sf, pyworld as pw
from scipy.signal import resample_poly

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")


def ap_stats(w, sr):
    w = w.astype(np.float64)
    f0, t = pw.harvest(w, sr, f0_floor=60, f0_ceil=600)
    ap = pw.d4c(w, f0, t, sr)
    v = f0 > 0
    if v.sum() == 0:
        return None
    a = ap[v]
    # average aperiodicity in 3 frequency regions (0-1k, 1-4k, 4-12k)
    nb = a.shape[1]
    return np.array([a[:, : max(1, nb // 12)].mean(), a[:, nb // 12: nb // 3].mean(), a[:, nb // 3:].mean()])


real = []
wavs = glob.glob("data/BZNSYP/**/*.wav", recursive=True)
for p in wavs[:: max(1, len(wavs) // 40)][:40]:
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    if sr != 24000:
        w = resample_poly(w, 24000, sr).astype(np.float32)
    s = ap_stats(w, 24000)
    if s is not None:
        real.append(s)
print("REAL AP (0-1k, 1-4k, 4-12k):", np.round(np.mean(real, 0), 3))

for tag, paths in [("orig6k", [f"out/wasm_demo/wasm_{i}.wav" for i in range(6)]),
                   ("manbo", [f"out/style_demo/wasm_manbo_s{i}.wav" for i in range(1, 6)])]:
    gen = []
    for p in paths:
        if not os.path.exists(p):
            continue
        w, sr = sf.read(p, dtype="float32")
        s = ap_stats(w, sr)
        if s is not None:
            gen.append(s)
    print(f"{tag} AP:", np.round(np.mean(gen, 0), 3))
