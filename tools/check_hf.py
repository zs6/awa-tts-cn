import os, glob, numpy as np, soundfile as sf, pyworld as pw
from scipy.signal import resample_poly

T = os.path.expandvars(r"%LOCALAPPDATA%\Temp\awa_cn_build")


def ltas(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    Tn = len(w) // 256
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)
    xp = np.pad(w, (256, 512), mode="reflect")
    idx = np.arange(Tn)[:, None] * 256 + np.arange(512)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * win[None, :], axis=1))
    L = np.log(mag + 1e-6)
    mel = np.log1p(np.linspace(0, 12000, 257) / 700.0)
    pos = np.log1p(np.linspace(0, 12000, 64) / 700.0) / mel[-1] * 256
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, 256); a = pos - i0
    return ((1 - a) * L[:, i0] + a * L[:, i1]).mean(0)


real = []
wavs = glob.glob("data/BZNSYP/**/*.wav", recursive=True)
for p in wavs[:: max(1, len(wavs) // 30)][:30]:
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    if sr != 24000:
        w = resample_poly(w, 24000, sr).astype(np.float32)
    real.append(ltas(p) if False else None) if False else None
    # compute from array
    Tn = len(w) // 256
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)
    xp = np.pad(w, (256, 512), mode="reflect")
    idx = np.arange(Tn)[:, None] * 256 + np.arange(512)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * win[None, :], axis=1))
    L = np.log(mag + 1e-6)
    mel = np.log1p(np.linspace(0, 12000, 257) / 700.0)
    pos = np.log1p(np.linspace(0, 12000, 64) / 700.0) / mel[-1] * 256
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, 256); a = pos - i0
    real.append(((1 - a) * L[:, i0] + a * L[:, i1]).mean(0))
rl = np.mean(real, 0)

bands = [(0, 6), (6, 12), (12, 18), (18, 24), (24, 32), (32, 42), (42, 52), (52, 64)]
labels = ["0-1.1k", "1.1-2.2k", "2.2-3.4k", "3.4-4.5k", "4.5-6k", "6-8k", "8-10k", "10-12k"]

for tag, paths in [("breath0(old)", [f"out/wasm_demo/wasm_{i}.wav" for i in range(6)]),
                   ("breath1.5(new)", [f"out/natural_demo/orig_{i}.wav" for i in range(6)])]:
    gl = np.mean([ltas(p) for p in paths if os.path.exists(p)], 0)
    d = gl - rl
    print(tag, " ".join(f"{lab}:{d[lo:hi].mean():+.1f}" for (lo, hi), lab in zip(bands, labels)))
