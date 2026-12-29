import os, numpy as np, soundfile as sf, pyworld as pw

SR = 24000
HOP = 1000 * 256 / SR


def load(p):
    w, sr = sf.read(p, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    return w, sr


def f0_ap(w, sr):
    w64 = w.astype(np.float64)
    f0, t = pw.harvest(w64, sr, f0_floor=70, f0_ceil=900, frame_period=HOP)
    ap = pw.d4c(w64, f0, t, sr)
    v = f0 > 0
    a = ap[v]
    nb = a.shape[1]
    prof = np.array([a[:, : max(1, nb // 12)].mean(), a[:, nb // 12: nb // 3].mean(), a[:, nb // 3:].mean()])
    return f0, ap, prof


def envelope(w, sr, f0):
    sp = pw.cheaptrick(w.astype(np.float64), f0, np.arange(len(f0)) * HOP / 1000.0 * sr / sr, sr)
    return sp


def avg_env(w, sr):
    w64 = w.astype(np.float64)
    f0, t = pw.harvest(w64, sr, f0_floor=70, f0_ceil=900, frame_period=HOP)
    sp = pw.cheaptrick(w64, f0, t, sr)
    v = f0 > 0
    e = 10 * np.log10(sp[v] + 1e-12).mean(0)
    return e


def analyze(tag, paths):
    f0meds, p10s, p90s, sds, durs, aps, envs, ltas = [], [], [], [], [], [], [], []
    for p in paths:
        w, sr = load(p)
        durs.append(len(w) / sr)
        f0, ap, prof = f0_ap(w, sr)
        v = f0[f0 > 0]
        f0meds.append(np.median(v)); p10s.append(np.percentile(v, 10)); p90s.append(np.percentile(v, 90)); sds.append(np.std(v))
        aps.append(prof)
        envs.append(avg_env(w, sr))
    print(f"{tag:8s} dur={np.mean(durs):.2f}s  F0 med={np.median(f0meds):.0f} p10={np.mean(p10s):.0f} p90={np.mean(p90s):.0f} sd={np.mean(sds):.0f}  AP={np.round(np.mean(aps,0),3)}")
    return dict(dur=np.array(durs), env=np.mean(envs, 0), f0med=np.median(f0meds), p10=np.mean(p10s), p90=np.mean(p90s))


ref = analyze("manbo", [f"out/manbo_ref/ref_{i}.wav" for i in range(6)])
base = analyze("base", [f"out/natural_demo/orig_{i}.wav" for i in range(6)])

# frequency grid of cheaptrick envelope (fft_size 1024 -> 513 bins up to 12000 Hz)
nb = len(ref["env"])
freqs = np.linspace(0, SR / 2, nb)

# Fit formant warp alpha and tilt: ref_env(f) ~ base_env(f/alpha) + c0 + c1*log2(f/1000)
def fit(env_src, env_tgt, fmin=300, fmax=9000):
    m = (freqs >= fmin) & (freqs <= fmax)
    f = freqs[m]
    tgt = env_tgt[m]
    x = np.log2(f / 1000.0)
    best = None
    for alpha in np.arange(0.80, 1.61, 0.005):
        src = np.interp(f / alpha, freqs, env_src)
        # least squares tgt ~ src + c0 + c1*x
        A = np.vstack([np.ones_like(x), x]).T
        coef, *_ = np.linalg.lstsq(A, tgt - src, rcond=None)
        resid = tgt - src - A @ coef
        mse = np.sqrt((resid ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, alpha, coef[0], coef[1])
    return best

mse, alpha, c0, c1 = fit(base["env"], ref["env"])
print(f"formant warp alpha={alpha:.3f}  offset={c0:+.1f} dB  tilt={c1:+.1f} dB/oct  resid={mse:.2f} dB")
print(f"pitch ratio ref/base = {ref['f0med']/base['f0med']:.3f}")
print(f"speed ratio base_dur/ref_dur (per sentence) = {np.round(base['dur']/ref['dur'],3)}  mean={np.mean(base['dur']/ref['dur']):.3f}")

# residual EQ curve after warp (for designing EQ): ref_env - base_env(f/alpha)
src_w = np.interp(freqs / alpha, freqs, base["env"])
diff = ref["env"] - src_w
bands = [(100, 400), (400, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 5000), (5000, 6500), (6500, 8000), (8000, 10000), (10000, 12000)]
print("residual EQ (ref - warped base) dB:", " ".join(f"{lo}-{hi}:{diff[(freqs>=lo)&(freqs<hi)].mean():+.1f}" for lo, hi in bands))
