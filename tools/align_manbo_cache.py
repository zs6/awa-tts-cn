#!/usr/bin/env python3
"""Align authentic Manbo TTS audio to phoneme boundaries via DTW against the base model,
then build an awa-tts acoustic cache (data/manbo_cache.pt) in the same format as build_cache.py.

Usage: align_manbo_cache.py --limit 2000 --workers 6
"""
import argparse, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

SR = 24000
HOP = 256
N_FFT = 512
N_MEL = 40
_W = None


def logmel(wav, n_mel=N_MEL):
    wav = np.asarray(wav, dtype=np.float32)
    T = len(wav) // HOP
    if T < 2:
        return np.zeros((2, n_mel), dtype=np.float32)
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    xp = np.pad(wav, (N_FFT // 2, N_FFT // 2 + HOP), mode="reflect")
    idx = np.arange(T)[:, None] * HOP + np.arange(N_FFT)[None, :]
    mag = np.abs(np.fft.rfft(xp[idx] * win[None, :], n=N_FFT, axis=1)) ** 2
    # simple triangular mel filterbank 60..7600 Hz
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    mels = np.linspace(hz2mel(60.0), hz2mel(7600.0), n_mel + 2)
    hz = mel2hz(mels)
    fb = np.zeros((n_mel, len(freqs)), dtype=np.float32)
    for b in range(n_mel):
        lo, ce, hi = hz[b], hz[b + 1], hz[b + 2]
        fb[b] = np.maximum(0.0, np.minimum((freqs - lo) / (ce - lo + 1e-9), (hi - freqs) / (hi - ce + 1e-9)))
    return np.log(mag @ fb.T + 1e-8).astype(np.float32)


def dtw_map(X, Y, band_ratio=0.35):
    """Return array map_end[i] = last manbo frame aligned to base frame i (T1,)."""
    Xn = X - X.mean(1, keepdims=True); Xn /= (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-6)
    Yn = Y - Y.mean(1, keepdims=True); Yn /= (np.linalg.norm(Yn, axis=1, keepdims=True) + 1e-6)
    T1, T2 = len(X), len(Y)
    INF = 1e9
    D = np.full((T1 + 1, T2 + 1), INF, dtype=np.float32)
    ptr = np.zeros((T1 + 1, T2 + 1), dtype=np.int8)
    D[0, 0] = 0.0
    R = max(20, int(band_ratio * T2))
    for i in range(1, T1 + 1):
        jc = int(round(i * T2 / T1))
        j0 = max(1, jc - R); j1 = min(T2, jc + R)
        xi = Xn[i - 1]
        for j in range(j0, j1 + 1):
            c = 1.0 - float(np.dot(xi, Yn[j - 1]))
            a = D[i - 1, j - 1]; b = D[i - 1, j]; d = D[i, j - 1]
            if a <= b and a <= d:
                D[i, j] = c + a; ptr[i, j] = 0
            elif b <= d:
                D[i, j] = c + b; ptr[i, j] = 1
            else:
                D[i, j] = c + d; ptr[i, j] = 2
    i, j = T1, T2
    map_end = np.zeros(T1, dtype=np.int32)
    while i > 0 and j > 0:
        if map_end[i - 1] < j - 1:
            map_end[i - 1] = j - 1
        p = ptr[i, j]
        if p == 0: i -= 1; j -= 1
        elif p == 1: i -= 1
        else: j -= 1
    return map_end, float(D[T1, T2])


def _init_worker():
    global _W
    import torch
    import cn_frontend as fe
    from train_voice import build_model
    import common as C
    ck = torch.load(os.path.join(ROOT, "out", "final_models", "awa-voice-cn-fp32.pt"), map_location="cpu", weights_only=False)
    m = build_model(ck["arch"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    _W = (torch, fe, C, m)


def _base_durations(m, C, ids, pit):
    import torch
    pros = torch.from_numpy(C.compute_prosody_v2_np(np.array(ids), np.array(pit))).unsqueeze(0)
    mask = torch.ones(1, len(ids), dtype=torch.float32)
    with torch.no_grad():
        _, dr, _, _, _, _ = m._encode(torch.tensor([ids]), pros, mask)
    idt = torch.tensor([ids])
    on = (idt == 1) | (idt == 2) | (idt == 4) | (idt >= 8) | (dr[..., 1] > 0)
    d = torch.where(on, dr[..., 0].clamp(0, 6).expm1().round().clamp_min(1), torch.zeros_like(dr[..., 0])).long()
    return d[0].tolist()


def _process(job):
    uid, text = job
    torch, fe, C, m = _W
    import soundfile as sf
    import build_cache as bc
    wpath = os.path.join(ROOT, "data", "manbo_wav", f"{uid}.wav")
    try:
        wav, sr = sf.read(wpath, dtype="float32")
        if wav.ndim > 1:
            wav = wav[:, 0]
        if sr != SR:
            wav = bc._resample_24k(wav, sr)
        ids, pit = fe.text_to_ids(text)
        d_base = _base_durations(m, C, ids, pit)
        T_base = sum(d_base)
        base_wav = m.synthesize_wav(ids, pit, torch.device("cpu"), seed=0)
        # make base frame count match T_base (synthesize_wav produces exactly T_base*HOP)
        mb = logmel(base_wav)[:T_base]
        mm = logmel(wav)
        T_manbo = len(mm)
        if len(mb) < 3 or T_manbo < 3:
            return {"id": uid, "error": "too short"}
        map_end, cost = dtw_map(mb, mm)
        # boundaries for each phone: start frames mapped via map_end
        b = [0]
        acc = 0
        for dd in d_base:
            acc += dd
            b.append(int(map_end[acc - 1]) + 1 if acc - 1 < len(map_end) else T_manbo)
        b[0] = 0
        b[-1] = T_manbo
        # enforce monotonic with >=1 frame per phone, fit exactly into T_manbo
        L = len(d_base)
        for k in range(1, L + 1):
            b[k] = max(b[k], b[k - 1] + 1)
        if b[L] > T_manbo:
            # compress from the end
            b[L] = T_manbo
            for k in range(L - 1, 0, -1):
                b[k] = min(b[k], b[k + 1] - 1)
        # if b[L] < T_manbo, extend last phone
        if b[L] < T_manbo:
            b[L] = T_manbo
        d = [max(1, b[k + 1] - b[k]) for k in range(L)]
        # fix total if mismatch (due to clamp)
        diff = T_manbo - sum(d)
        if diff != 0:
            k = int(np.argmax(d))
            d[k] = max(1, d[k] + diff)
        f0, sh, sn = bc.extract_features(wav, SR)
        Tf = len(f0)
        if Tf != T_manbo:
            T_manbo = Tf
            # rescale durations to Tf
            ratio = Tf / max(sum(d), 1)
            d = [max(1, int(round(x * ratio))) for x in d]
            k = int(np.argmax(d))
            d[k] = max(1, d[k] + (Tf - sum(d)))
        return dict(id=uid, ids=ids, pit=pit, d=d, f0=bc.f0_to_log(f0), sh=sh, sn=sn, cost=cost)
    except Exception as e:  # noqa: BLE001
        return {"id": uid, "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "manbo_cache.pt"))
    a = ap.parse_args()
    from build_cache import read_prosody_labels
    items = read_prosody_labels(os.path.join(ROOT, "data", "BZNSYP", "ProsodyLabeling", "000001-010000.txt"))
    jobs = []
    for uid, text, _ in items:
        if not os.path.exists(os.path.join(ROOT, "data", "manbo_wav", f"{uid}.wav")):
            continue
        import re
        t = re.sub(r"#\d+", "", text).replace("#", "").strip()
        if not re.search(r"[\u4e00-\u9fff]", t):
            continue
        jobs.append((uid, t))
        if a.limit and len(jobs) >= a.limit:
            break
    print(f"align jobs {len(jobs)}", flush=True)
    t0 = time.time()
    results, errs = [], []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker) as ex:
        for k, r in enumerate(ex.map(_process, jobs, chunksize=8)):
            if "error" in r:
                errs.append(r)
            else:
                results.append(r)
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print(f"  {k+1}/{len(jobs)} ok={len(results)} err={len(errs)} ({time.time()-t0:.0f}s)", flush=True)
    for e in errs[:10]:
        print("  ERR", e["id"], e["error"], flush=True)

    import torch
    ids_all, pit_all, d_all, raw_all = [], [], [], []
    f0s, shs, sns = [], [], []
    p_off, f_off = [0], [0]
    for r in results:
        ids_all += r["ids"]; pit_all += r["pit"]; d_all += r["d"]
        raw_all += [[float(np.log1p(x)), 1.0] for x in r["d"]]
        f0s.append(r["f0"]); shs.append(r["sh"]); sns.append(r["sn"])
        p_off.append(len(ids_all)); f_off.append(f_off[-1] + len(r["f0"]))
    cache = dict(
        ids=torch.tensor(ids_all, dtype=torch.int16),
        pit=torch.tensor(pit_all, dtype=torch.int8),
        d=torch.tensor(d_all, dtype=torch.int16),
        raw=torch.tensor(raw_all, dtype=torch.float32),
        p_off=torch.tensor(p_off, dtype=torch.int64),
        f_off=torch.tensor(f_off, dtype=torch.int64),
        f0=torch.from_numpy(np.concatenate(f0s).astype(np.float32)),
        sh=torch.from_numpy(np.concatenate(shs).astype(np.float16)),
        sn=torch.from_numpy(np.concatenate(sns).astype(np.float16)),
    )
    torch.save(cache, a.out)
    print(f"saved {a.out}: {len(results)} utts, {len(ids_all)} phones, {f_off[-1]} frames ({f_off[-1]*HOP/SR/3600:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
