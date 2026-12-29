import numpy as np, soundfile as sf

def spec_frames(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w[:, 0]
    T = len(w) // 256
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 512)
    xp = np.pad(w, (256, 512), mode="reflect")
    idx = np.arange(T)[:, None] * 256 + np.arange(512)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * win[None, :], axis=1)) ** 2
    f = np.fft.rfftfreq(512, 1 / 24000)
    def band(lo, hi):
        return 10 * np.log10(mag[:, (f >= lo) & (f < hi)].sum(1) + 1e-12)
    return band(0, 1000), band(1000, 3000), band(3000, 6000), band(6000, 12000)

for name, a, b in [("s1 今天天气不错", "out/wasm_demo/wasm_0.wav", "out/natural_demo/orig_0.wav")]:
    old = spec_frames(a); new = spec_frames(b)
    T = min(len(old[0]), len(new[0]))
    print(name, "frames", T)
    print("t(s)   old[1-3k,3-6k]   new[1-3k,3-6k]   diff(3-6k)")
    for t in range(0, min(T, 60), 3):
        print(f"{t*256/24000:.2f}  {old[1][t]:6.1f} {old[2][t]:6.1f} | {new[1][t]:6.1f} {new[2][t]:6.1f} | {new[2][t]-old[2][t]:+5.1f}")
